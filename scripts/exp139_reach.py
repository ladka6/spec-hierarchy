"""exp139: how much of the text does the target need to make the choice the drafter misses?

exp138: at 938 drafter failures the target is rarely torn (7% near ties) and gives the drafter's token a median of 0.04.
So it has settled something the drafter has not. Two sources:
  near text   the last few tokens are enough for the target: what it adds is in its weights (habit, knowledge)
  far text    it needs the earlier answer or the question: what it adds was worked out from this text
Every site is read again with only the last N tokens before it, behind the usual empty answer header, by the target and
by the drafter. All windows lie inside the answer, so the columns are nested: last N < whole answer < answer + question.

"picks T": the model's first choice is T, the target's own token with the full text (1.00 there by construction).
The drafter with the full text is 0 at failures and 1 at successes, also by construction. A cut window changes any
model's choice a little at random, so the drafter's row at the failures is the floor to compare the target with.
Successes are matched on drafter confidence. "clear": the target's P(T) / P(D) is at least 4 with the full text.
Limits: near text is not proof of habit (copying and grammar are near too); a cut text is unusual input; one untrained
pair, no block drafter; short answers, so "far" means at most a few hundred tokens.

  python scripts/exp139_reach.py --smoke
  python scripts/exp139_reach.py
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

HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


@torch.inference_mode()
def read(model, S, texts, starts, header, windows, dev, batch=32):
    """log-probabilities of T and D and whether T is first, per site: windows, whole answer, full text"""
    out = torch.zeros(len(S), len(windows) + 2, 3)

    def put(i, c, lp):
        T, D = S[i]["T"], S[i]["D_"]
        out[i, c] = torch.tensor([lp[T], lp[D], float(lp.argmax() == T)])

    for c, n in enumerate(windows):
        for b in range(0, len(S), batch):
            x = torch.stack([torch.cat([header, texts[s["prompt"]][s["p"] - n:s["p"]]]) for s in S[b:b + batch]])
            lp = model(x.to(dev), use_cache=False).logits[:, -1].float().cpu().log_softmax(-1)
            for j in range(len(lp)):
                put(b + j, c, lp[j])
    for pi in sorted({s["prompt"] for s in S}):
        x, n0 = texts[pi], starts[pi]
        for c, (seq, shift) in enumerate([(torch.cat([header, x[n0:]]), n0 - len(header)), (x, 0)], len(windows)):
            lp = model(seq[None].to(dev), use_cache=False).logits[0].float().cpu().log_softmax(-1)
            for i, s in enumerate(S):
                if s["prompt"] == pi:
                    put(i, c, lp[s["p"] - 1 - shift])
    return out


def report(S, res, windows):
    wrong = torch.tensor([s["wrong"] for s in S])
    group = torch.tensor([s["prompt"] for s in S])
    clear = res["target"][:, -1, 0] - res["target"][:, -1, 1] >= torch.log(torch.tensor(4.0))
    cols = [f"last {n}" for n in windows] + ["answer", "+question"]
    for title, keep in (("all pairs", torch.ones(len(S), dtype=torch.bool)), ("clear choices only", clear)):
        print(f"\n{title}: share of sites where the model picks T, 95% over prompts")
        print(f"{'':20s}   n  " + "".join(f"{c:>25s}" for c in cols))
        for name, w in (("failures", wrong), ("successes", ~wrong)):
            for m in ("target", "drafter"):
                k = keep & w
                if k.any():
                    v = [fmt(boot(res[m][k, c, 2].tolist(), group[k].tolist())) for c in range(len(cols))]
                    print(f"{name:10s} {m:8s} {int(k.sum()):5d}  " + "".join(f"{a:>25s}" for a in v))
    k = clear & wrong
    if k.any():
        print("\nclear failures: median probability of T")
        for m in ("target", "drafter"):
            print(f"{m:10s} " + "  ".join(f"{c} {v:.2f}" for c, v in zip(cols, res[m][k, :, 0].exp().median(0).values)))
        first = res["target"][:, :, 2].flip(1).cumprod(1).sum(1)      # length of the unbroken run ending at the full text
        need = [cols[int(len(cols) - f)] if f else "never" for f in first]
        print("\nclear failures: smallest text from which the target picks T and keeps it")
        for c in cols:
            idx = [i for i in range(len(S)) if k[i] and need[i] == c]
            print(f"\n{c}: {len(idx) / int(k.sum()):.2f}")
            for i in idx[:6]:
                print(f"   {S[i]['ctx'][-70:]!r} -> {S[i]['T_txt']!r} / {S[i]['D_txt']!r}")


@torch.inference_mode()
def run(target, draft, tok, prompts, args, dev, header):
    sites, texts, _ = collect(args, tok, target, draft, prompts, dev)
    texts = [t.cpu() for t in texts]
    starts = [encode(tok, p).shape[1] for p in prompts]
    windows = args.windows
    sites = [s for s in sites if s["p"] - starts[s["prompt"]] > max(windows)]
    S = pair_up(sites, args.pairs)
    for s in S:
        s["D_"] = s["other"]
        s["ctx"] = tok.decode(texts[s["prompt"]][max(0, s["p"] - 40):s["p"]])
        s["T_txt"], s["D_txt"] = tok.decode([s["T"]]), tok.decode([s["D_"]])
    print(f"[sites] {sum(s['wrong'] for s in S)} failures and as many matched successes, each at least "
          f"{max(windows)} tokens into the answer", flush=True)
    res = {}
    for name, m in (("target", target), ("drafter", draft)):
        res[name] = read(m, S, texts, starts, header, windows, dev)
        print(f"[read] {name}", flush=True)
    return S, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--windows", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.prompts, args.max_new, args.pairs = 6, 100, 30
    from transformers import AutoTokenizer

    dev, dt = device_and_dtype(args)
    tok = AutoTokenizer.from_pretrained(args.target)
    header = torch.tensor(tok.encode(HEADER, add_special_tokens=False))
    S, res = run(load(args.target, dev, dt), load(args.draft, dev, dt), tok, PROMPTS[: args.prompts], args, dev, header)
    report(S, res, args.windows)
    path = Path("results") / f"exp139_{args.target.split('/')[-1]}{'_smoke' if args.smoke else ''}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"args": vars(args), "sites": S, **{k: v.tolist() for k, v in res.items()}}))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
