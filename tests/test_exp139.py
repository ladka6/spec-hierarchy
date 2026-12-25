"""exp139 on tiny random models: each column is the plain model on exactly the text it claims to show."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp137_flip  # noqa: E402
import exp139_reach as e  # noqa: E402


class Tok:
    eos_token_id = 0

    def decode(self, ids):
        return " ".join(map(str, [int(i) for i in ids]))


def test():
    torch.manual_seed(0)
    kw = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=128, head_dim=8, eos_token_id=None)
    t, d = (Qwen3ForCausalLM(Qwen3Config(**kw)).eval() for _ in range(2))
    d.load_state_dict({k: v + 0.03 * v.std() * torch.randn_like(v) for k, v in t.state_dict().items()})
    e.encode = exp137_flip.encode = lambda tok, p: torch.tensor([p])
    header, prompts = torch.tensor([90, 91]), [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
    args = SimpleNamespace(max_new=60, pairs=20, windows=[4, 8])
    S, res = e.run(t, d, Tok(), prompts, args, "cpu", header)
    assert S and sum(s["wrong"] for s in S) * 2 == len(S)
    with torch.inference_mode():
        for i, s in enumerate(S):
            x = t.generate(torch.tensor([prompts[s["prompt"]]]), max_new_tokens=60, do_sample=False, pad_token_id=0)[0]
            n0, p = len(prompts[s["prompt"]]), s["p"]
            assert p - n0 > 8 and int(x[p]) == s["T"]
            for m, name in ((t, "target"), (d, "drafter")):
                for c, seq in enumerate([torch.cat([header, x[p - 4:p]]), torch.cat([header, x[p - 8:p]]),
                                         torch.cat([header, x[n0:p]]), x[:p]]):
                    lp = m(seq[None], use_cache=False).logits[0, -1].log_softmax(-1)
                    assert abs(float(lp[s["T"]]) - float(res[name][i, c, 0])) < 1e-4, (name, c)
                    assert abs(float(lp[s["D_"]]) - float(res[name][i, c, 1])) < 1e-4
    w = torch.tensor([s["wrong"] for s in S])
    assert res["target"][:, -1, 2].all() and not res["drafter"][w, -1, 2].any() and res["drafter"][~w, -1, 2].all()
    res = {k: v.clone() for k, v in res.items()}
    res["target"][:, -1, 1] -= 5  # make every choice clear so the whole report runs
    e.report(S, res, args.windows)


if __name__ == "__main__":
    test()
    print("ok")
