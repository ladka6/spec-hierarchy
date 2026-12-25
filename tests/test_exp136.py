"""exp136 on tiny random models (CPU): the explicit mask, the attention cut and the score do what the docstring says."""
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp136_settle import SHARES, CutAttention, inputs_at, read_prefix, run, score  # noqa: E402

KW = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
          num_key_value_heads=2, max_position_embeddings=128)


def check(model):
    model.eval()
    x = torch.randint(0, 97, (20,))
    p, T, W = 12, int(x[12]), (int(x[12]) + 5) % 97
    y = x.clone()
    y[p - 1] = (y[p - 1] + 1) % 97
    emb = model.get_input_embeddings().weight
    cut = CutAttention(model)
    with torch.inference_mode():
        mid = inputs_at(emb, T, W, emb.mean(0))
        kv, h = read_prefix(model, x[:p], len(mid))
        hs, lg = run(model, kv, p, mid, x[13:16])
        out = model(x[None, :16], use_cache=False, output_hidden_states=True)
        assert torch.allclose(lg[0], out.logits[0, 12:], atol=1e-4), "cached pass differs from the plain model"
        assert torch.allclose(h[2], out.hidden_states[2][0, p - 1], atol=1e-4)
        assert torch.allclose(run(model, kv, p, mid, x[13:16])[0], hs, atol=1e-6), "the cache was not restored"
        s = score(hs)
        assert torch.allclose(s[0, 0, :5], torch.tensor(SHARES), atol=1e-4), "a mix does not start at its share"
        cut.first, cut.p = 2, p
        hc, _ = run(model, kv, p, mid, x[13:16])
        assert torch.allclose(hc[:3], hs[:3], atol=1e-5), "cut acts below its first layer"
        assert not torch.allclose(hc[3], hs[3], atol=1e-4), "cut does nothing"
        # with the cut in every layer, position p must not notice a change of token p-1
        cut.first = None
        ky, _ = read_prefix(model, y[:p], len(mid))
        cut.first = 0
        a, b = (run(model, k, p, mid, x[13:13])[0] for k in (kv, ky))
        assert torch.allclose(a, b, atol=1e-5), "position p still sees p-1 under a full cut"
        cut.first = None
        assert not torch.allclose(run(model, ky, p, mid, x[13:13])[0], hs[:, :, :1], atol=1e-4)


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
