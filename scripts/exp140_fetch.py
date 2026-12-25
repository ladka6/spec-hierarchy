"""exp140: is what the target takes from the far text already waiting in recent tokens, or must new tokens fetch it?

exp139: at 46% of the clear failures the target loses its token with only the last 64 tokens (23% at the successes).
The far text is old, so the target has long finished computing on it. Two ways it can reach the next decision:
  waiting   recent, finished tokens already carry it. New tokens only look at their neighbours
  fetched   the new tokens themselves must look back at the far text, in their own layers
In speculative decoding the new tokens are the unverified ones, so only "fetched" is work that is really missing there.

The full text stays in place. The last k tokens before the decision are forbidden to attend to anything more than 64
tokens before it (the first 3 template tokens stay visible: they carry no content). Older tokens are untouched.
  none     nothing forbidden
  k=1..16  the newest k tokens are blind to the far text; tokens before them saw it as usual
  k=64     the whole near text is blind: the far text cannot reach the decision at all
  low/high k=16, forbidden only in the lower / upper half of the layers
T kept at k=16 and lost at k=64: waiting. Already lost at k=16: fetched by the newest tokens.
Sites as in exp139 (each more than 64 tokens into the answer, successes matched on drafter confidence).
Limits: forbidding attention is an intervention the model never trained with, the successes show its general cost;
one model pair, greedy text; "waiting" does not yet say that a drafter could read it.

  python scripts/exp140_fetch.py --smoke
  python scripts/exp140_fetch.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp136_settle import PROMPTS, boot, device_and_dtype, encode, fmt, load  # noqa: E402
from exp137_flip import collect, pair_up  # noqa: E402

KEEP = 3          # template tokens at the start that stay visible
CONDS = [("none", 0, "all"), ("k=1", 1, "all"), ("k=4", 4, "all"), ("k=16", 16, "all"), ("k=64", 64, "all"),
         ("16 low", 16, "low"), ("16 high", 16, "high")]


class Blind:
    """gives every layer its own attention mask while .masks is set (one mask per layer)"""

    def __init__(self, model):
        self.masks, self.calls = None, 0
        for i, layer in enumerate(model.model.layers):
            layer.register_forward_pre_hook(self.hook(i), with_kwargs=True)

    def hook(self, i):
        def f(module, a, kw):
            if self.masks is None:
                return None
            self.calls += 1
            return a, {**kw, "attention_mask": self.masks[i]}
        return f


def layer_masks(p, near, L, dt, dev):
    """L masks [conditions, 1, p, p], additive"""
    lo = torch.finfo(dt).min
    base = torch.full((p, p), lo, dtype=dt, device=dev).triu(1)
    kinds = {}
    for half in ("low", "high"):
        m = base.repeat(len(CONDS), 1, 1, 1)
        for c, (_, k, where) in enumerate(CONDS):
            if k and where in ("all", half):
                m[c, 0, p - min(k, near):, KEEP:p - near] = lo
        kinds[half] = m
    return [kinds["low" if i < L // 2 else "high"] for i in range(L)]


@torch.inference_mode()
def read(model, blind, S, texts, near, dev):
    """[sites, conditions, 3]: log P(T), log P(D), T is first"""
    L, dt = model.config.num_hidden_layers, model.get_input_embeddings().weight.dtype
    out = torch.zeros(len(S), len(CONDS), 3)
    for i, s in enumerate(S):
        p = s["p"]
        x = texts[s["prompt"]][:p].to(dev)[None].expand(len(CONDS), -1)
        blind.masks = layer_masks(p, near, L, dt, dev)
        h = model.model(input_ids=x, attention_mask=blind.masks[0], use_cache=False).last_hidden_state[:, -1]
        blind.masks = None
        lp = model.lm_head(h).float().cpu().log_softmax(-1)
        out[i] = torch.stack([lp[:, s["T"]], lp[:, s["other"]], (lp.argmax(-1) == s["T"]).float()], -1)
        if (i + 1) % 100 == 0:
            print(f"[read] {i + 1}/{len(S)}", flush=True)
    return out


def report(S, r):
    wrong = torch.tensor([s["wrong"] for s in S])
    group = torch.tensor([s["prompt"] for s in S])
    clear = r[:, 0, 0] - r[:, 0, 1] >= torch.log(torch.tensor(4.0))
    names = [c[0] for c in CONDS]
    far = names.index("k=64")
    lost = r[:, far, 2] == 0
    head = f"{'':28s}   n  " + "".join(f"{n:>25s}" for n in names)

    def row(name, k):
        if k.any():
            v = [fmt(boot(r[k, c, 2].tolist(), group[k].tolist())) for c in range(len(names))]
            print(f"{name:28s} {int(k.sum()):4d}  " + "".join(f"{a:>25s}" for a in v))

    print("\n1. share of sites where the target still picks T, 95% over prompts\n" + head)
    row("clear failures", clear & wrong)
    row("clear successes", clear & ~wrong)
    row("all failures", wrong)
    row("all successes", ~wrong)
    print("\n2. only sites that need the far text (T is lost at k=64)\n" + head)
    row("clear failures", clear & wrong & lost)
    row("clear successes", clear & ~wrong & lost)
    print("\n3. the same sites, median P(T)\n" + f"{'':28s}   n  " + "".join(f"{n:>10s}" for n in names))
    for name, k in (("clear failures", clear & wrong & lost), ("clear successes", clear & ~wrong & lost)):
        if k.any():
            print(f"{name:28s} {int(k.sum()):4d}  " + "".join(f"{v:10.2f}" for v in r[k, :, 0].exp().median(0).values))
    k16 = names.index("k=16")
    for title, keep in (("waiting: kept at k=16, lost at k=64", r[:, k16, 2] == 1), ("fetched: lost at k=16",
                                                                                r[:, k16, 2] == 0)):
        print(f"\n{title}, clear failures: context -> T / D")
        for i in torch.nonzero(clear & wrong & lost & keep)[:12, 0].tolist():
            print(f"   {S[i]['ctx'][-70:]!r} -> {S[i]['T_txt']!r} / {S[i]['D_txt']!r}")


@torch.inference_mode()
def run(target, draft, tok, prompts, args, dev):
    sites, texts, _ = collect(args, tok, target, draft, prompts, dev)
    starts = [encode(tok, p).shape[1] for p in prompts]
    S = pair_up([s for s in sites if s["p"] - starts[s["prompt"]] > args.near], args.pairs)
    for s in S:
        s["ctx"] = tok.decode(texts[s["prompt"]][max(0, s["p"] - 40):s["p"]])
        s["T_txt"], s["D_txt"] = tok.decode([s["T"]]), tok.decode([s["other"]])
    print(f"[sites] {len(S) // 2} failures and as many matched successes", flush=True)
    return S, texts, read(target, Blind(target), S, texts, args.near, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--near", type=int, default=64)
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.prompts, args.max_new, args.pairs = 6, 100, 30
    from transformers import AutoTokenizer

    dev, dt = device_and_dtype(args)
    tok = AutoTokenizer.from_pretrained(args.target)
    S, _, r = run(load(args.target, dev, dt), load(args.draft, dev, dt), tok, PROMPTS[: args.prompts], args, dev)
    report(S, r)
    path = Path("results") / f"exp140_{args.target.split('/')[-1]}{'_smoke' if args.smoke else ''}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"args": vars(args), "conds": CONDS, "sites": S, "read": r.tolist()}))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
