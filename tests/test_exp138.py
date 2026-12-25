"""exp138 on tiny random models: ratios, ranks and buckets agree with a direct computation."""
import sys
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp138_choice as e  # noqa: E402


class Tok:
    eos_token_id = 0

    def decode(self, ids):
        return " ".join(map(str, [int(i) for i in ids]))


def test():
    torch.manual_seed(0)
    kw = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=128, head_dim=8, eos_token_id=None)
    t, d = (Qwen3ForCausalLM(Qwen3Config(**kw)).eval() for _ in range(2))
    d.load_state_dict({k: v + 0.03 * v.std() * torch.randn_like(v) for k, v in t.state_dict().items()})  # mostly agrees
    e.encode = lambda tok, p: torch.tensor([p])
    s = e.collect(t, d, Tok(), [[1, 2, 3], [4, 5, 6, 7]], 60, "cpu")
    assert 0 < sum(a["wrong"] for a in s) < len(s)
    assert all(a["ratio"] >= 0.999 and a["T"] != a["D"] and a["tD_rank"] >= 2 for a in s)
    assert all(abs(a["ratio"] - a["tT"] / a["tD"]) < 1e-3 * a["ratio"] for a in s)
    assert all((a["dT_rank"] == 1) == (not a["wrong"]) for a in s)
    assert e.shares([1.0, 2.0, 10.0, 100.0]) == [.25] * 4
    e.report(s, s)


if __name__ == "__main__":
    test()
    print("ok")
