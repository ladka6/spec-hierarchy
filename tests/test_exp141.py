"""exp141 on tiny random models: cached rows equal the plain model, blocked text does not leak, the drafter sees no
feature at or after its anchor, and every site is what it claims to be."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp141_dflash_fetch as e  # noqa: E402
from third_party.ddtree_official.model.dflash import DFlashDraftModel  # noqa: E402

KW = dict(vocab_size=23, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
          max_position_embeddings=256, head_dim=8, eos_token_id=None)


class Tok:
    eos_token_id = 0

    def decode(self, ids):
        return " ".join(map(str, [int(i) for i in ids]))


def cache_of(t, x):
    kv = e.DynamicCache()
    t(x[None], past_key_values=kv, use_cache=True)
    return [(l.keys, l.values) for l in kv.layers]


@torch.inference_mode()
def test():
    torch.manual_seed(0)
    t = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=4, **KW)).eval()
    c = Qwen3Config(num_hidden_layers=2, **KW)
    c.num_target_layers, c.block_size = 4, 16
    c.dflash_config = {"mask_token_id": 22, "target_layer_ids": [0, 2]}
    c._attn_implementation = "sdpa"
    d = DFlashDraftModel(c).eval()
    # the drafter: features at or after the anchor must not matter, earlier ones must
    x, f = torch.randint(0, 22, (60,)), torch.randn(1, 60, 64)
    g, h = f.clone(), f.clone()
    g[:, 30:] += 1
    h[:, 29] += 1
    a = e.draft_block(d, t, f, x, 30)
    assert a.shape == (15, 23) and torch.equal(a, e.draft_block(d, t, g, x, 30))
    assert not torch.allclose(a, e.draft_block(d, t, h, x, 30), atol=1e-4)
    # sites and scores
    e.encode = lambda tok, p: torch.tensor([p])
    args = SimpleNamespace(max_new=120, stride=1, pairs=30, near=64)
    texts, caches, wrong, right, _ = e.collect(t, d, Tok(), [[1, 2, 3], [4, 5, 6, 7], [8, 9]], args, "cpu")
    assert wrong
    S = wrong[:20] + right[:20]
    r = e.read(t, S, texts, caches, 64, "cpu")
    for i, s in enumerate(S):
        z = texts[s["prompt"]]
        lp = t(z[None, :s["p"]], use_cache=False).logits[0, -1].log_softmax(-1)
        assert int(z[s["p"]]) == s["T"] != s["D"] and 1 <= s["gap"] <= 15
        assert abs(float(lp[s["T"]]) - float(r[i, 0, 0])) < 1e-4 and r[i, 0, 2] == 1
    # leaks: change old text only (columns KEEP..35 of p=100), then only text before the gap
    x = torch.randint(0, 22, (100,))
    site = [{"prompt": 0, "p": 100, "gap": 7, "T": 5, "D": 6}]
    y = x.clone()
    y[e.KEEP:36] = torch.randint(0, 22, (33,))
    a, b = (e.read(t, site, [v], [cache_of(t, v)], 64, "cpu")[0, :, 0] for v in (x, y))
    moved = dict(zip(e.CONDS, ((a - b).abs() > 1e-5).tolist()))
    assert not moved.pop("near") and not moved.pop("gap all") and all(moved.values()), moved
    y = x.clone()
    y[e.KEEP:93] = torch.randint(0, 22, (90,))
    b = e.read(t, site, [y], [cache_of(t, y)], 64, "cpu")[0, :, 0]
    moved = dict(zip(e.CONDS, ((a - b).abs() > 1e-5).tolist()))
    assert not moved.pop("gap all") and all(moved.values()), moved
    assert len({round(float(v), 6) for v in a}) == len(e.CONDS)
    m = e.match([{"conf": .5, "gap": 3, "prompt": 0, "p": 1}], [{"conf": .5, "gap": 2, "prompt": 0, "p": 2},
                {"conf": .51, "gap": 3, "prompt": 0, "p": 3}], 5)
    assert len(m) == 2 and m[1]["p"] == 3
    for s in S:
        s.update(ctx="c", T_txt="t", D_txt="d")
    r = r.clone()
    r[:, 0, 1] -= 5
    e.report(S, r)


if __name__ == "__main__":
    test()
    print("ok")
