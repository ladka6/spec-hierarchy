"""exp136 on tiny random models (CPU): the explicit mask, the attention cut and the score do what the docstring says."""
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp136_settle import CutAttention, inputs_at, run, score  # noqa: E402

KW = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
          num_key_value_heads=2, max_position_embeddings=128)


def check(model):
    model.eval()
    x = torch.randint(0, 97, (20,))
    p, T, W = 12, int(x[12]), (int(x[12]) + 5) % 97
    emb = model.get_input_embeddings().weight
    cut = CutAttention(model, 2)
    with torch.inference_mode():
        mid = inputs_at(emb, T, W, emb.mean(0))
        hs, lg = run(model, x[:p], mid, x[13:16])
        ref = model(x[None, :16], use_cache=False).logits[0, 12:]
        assert torch.allclose(lg[0], ref, atol=1e-4), "explicit mask changes the model"
        s = score(hs)
        assert torch.allclose(s[0, 0, :2], torch.tensor([0.5, 0.3]), atol=1e-4), "mix does not start at 0.5 / 0.3"
        cut.p = p
        hc, _ = run(model, x[:p], mid, x[13:16])
        assert torch.allclose(hc[:3], hs[:3], atol=1e-5), "cut acts below its first layer"
        assert not torch.allclose(hc[3], hs[3], atol=1e-4), "cut does nothing"
        y = x.clone()
        y[p - 1] = (y[p - 1] + 1) % 97
        # with the cut in every layer, position p must not notice a change of token p-1
        cut.p = None
    full = CutAttention(model, 0)
    with torch.inference_mode():
        full.p = p
        a = run(model, x[:p], mid, x[13:13])[0]
        b = run(model, y[:p], mid, x[13:13])[0]
        assert torch.allclose(a, b, atol=1e-5), "position p still sees p-1 under a full cut"
        full.p = None
        b = run(model, y[:p], mid, x[13:13])[0]
        assert not torch.allclose(a, b, atol=1e-4)


def test_qwen3():
    torch.manual_seed(0)
    check(Qwen3ForCausalLM(Qwen3Config(head_dim=8, **KW)))


def test_llama():
    torch.manual_seed(0)
    check(LlamaForCausalLM(LlamaConfig(**KW)))


if __name__ == "__main__":
    test_qwen3()
    test_llama()
    print("ok")
