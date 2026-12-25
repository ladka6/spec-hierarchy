"""exp140 on tiny random models: "none" is the plain model, and far text reaches the decision only where it may."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp137_flip  # noqa: E402
import exp140_fetch as e  # noqa: E402


class Tok:
    eos_token_id = 0

    def decode(self, ids):
        return " ".join(map(str, [int(i) for i in ids]))


def test():
    torch.manual_seed(0)
    kw = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=256, head_dim=8, eos_token_id=None)
    t, d = (Qwen3ForCausalLM(Qwen3Config(**kw)).eval() for _ in range(2))
    d.load_state_dict({k: v + 0.03 * v.std() * torch.randn_like(v) for k, v in t.state_dict().items()})
    e.encode = exp137_flip.encode = lambda tok, p: torch.tensor([p])
    S, texts, r = e.run(t, d, Tok(), [[1, 2, 3], [4, 5, 6, 7], [8, 9]], SimpleNamespace(max_new=110, pairs=20, near=64),
                        "cpu")
    assert S
    with torch.inference_mode():
        for i, s in enumerate(S):
            lp = t(texts[s["prompt"]][None, :s["p"]], use_cache=False).logits[0, -1].log_softmax(-1)
            assert abs(float(lp[s["T"]]) - float(r[i, 0, 0])) < 1e-4 and r[i, 0, 2] == 1
    # one site, old and changed far text
    x = torch.randint(0, 97, (100,))
    y = x.clone()
    y[e.KEEP:36] = torch.randint(0, 97, (33,))
    site = [{"prompt": 0, "p": 100, "T": 5, "other": 6}]
    b = e.Blind(t)
    a, c = (e.read(t, b, site, [z], 64, "cpu")[0, :, 0] for z in (x, y))
    moved = dict(zip([n for n, _, _ in e.CONDS], ((a - c).abs() > 1e-5).tolist()))
    assert b.calls == 8 and moved.pop("k=64") is False and all(moved.values()), moved
    assert len({round(float(v), 6) for v in a}) == len(e.CONDS), "two conditions are the same"
    # which rows may look where, per layer half
    m = e.layer_masks(100, 64, 4, torch.float32, "cpu")
    low, high = m[0], m[3]
    seen = lambda k, row: int((k[row] > -1).sum())
    assert seen(low[3, 0], 99) == 100 - 33 and seen(low[3, 0], 83) == 84 and seen(low[1, 0], 98) == 99
    assert seen(low[5, 0], 99) == 67 and seen(high[5, 0], 99) == 100
    assert seen(low[6, 0], 99) == 100 and seen(high[6, 0], 99) == 67
    r = r.clone()
    r[:, 0, 1] -= 5
    e.report(S, r)


if __name__ == "__main__":
    test()
    print("ok")
