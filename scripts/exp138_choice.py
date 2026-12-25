"""exp138: at a drafter failure, was the target sure, or was it a close call for the target too?

Reading the 400 failures of exp137, most of the drafter's tokens look like good continuations. Two different things
could be behind that, and the text alone cannot tell them apart:
  close call   the target gives both tokens a similar probability; greedy decoding picks one of two equals
  clear        the target strongly prefers T, though D reads fine to us: it knows something the drafter does not
No probe and no training: only the final probabilities of the target and the drafter at every position.

T: the target's greedy token. D: the drafter's first choice. "ratio": target's P(T) / P(D).
The right sites are matched one to one with wrong sites on drafter confidence; their D is the drafter's 2nd choice.
Limits: a small autoregressive drafter, one model pair, greedy text. "Close" says nothing about whether D is a good
continuation in the end, only that the target nearly chose it.

  python scripts/exp138_choice.py --smoke
  python scripts/exp138_choice.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp136_settle import PROMPTS, device_and_dtype, encode, load  # noqa: E402
from exp137_flip import pair_up  # noqa: E402

EDGES = [1.5, 4.0, 20.0]
NAMES = ["< 1.5x", "1.5-4x", "4-20x", "> 20x"]


def shares(ratios):
    b = torch.bucketize(torch.tensor(ratios), torch.tensor(EDGES), right=True)
    return (torch.bincount(b, minlength=4).float() / max(len(ratios), 1)).tolist()


def quart(v):
    return torch.quantile(torch.tensor(v), torch.tensor([.25, .5, .75])).tolist()


@torch.inference_mode()
def collect(target, draft, tok, prompts, max_new, dev):
    sites = []
    for pi, prompt in enumerate(prompts):
        ids = encode(tok, prompt).to(dev)
        n0 = ids.shape[1]
        x = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                            temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id or 0)[0]
        lt = target(x[None], use_cache=False).logits[0].float().cpu().log_softmax(-1)
        ld = draft(x[None], use_cache=False).logits[0].float().cpu().log_softmax(-1)
        val, idx = ld.topk(2, -1)
        best = lt.argmax(-1)
        for p in range(n0 + 4, len(x) - 1):
            T, (a, b) = int(x[p]), idx[p - 1].tolist()
            if int(best[p - 1]) != T:
                continue
            o = a if a != T else b
            sites.append({"prompt": pi, "p": p, "T": T, "D": o, "wrong": a != T, "conf": float(val[p - 1, 0].exp()),
                          "tT": float(lt[p - 1, T].exp()), "tD": float(lt[p - 1, o].exp()),
                          "ratio": float((lt[p - 1, T] - lt[p - 1, o]).exp()),
                          "dT": float(ld[p - 1, T].exp()), "dT_rank": int((ld[p - 1] > ld[p - 1, T]).sum()) + 1,
                          "tD_rank": int((lt[p - 1] > lt[p - 1, o]).sum()) + 1,
                          "ctx": tok.decode(x[max(0, p - 30):p]), "T_txt": tok.decode([T]), "D_txt": tok.decode([o])})
        print(f"[text] {pi + 1}/{len(prompts)}: {sum(s['wrong'] for s in sites)} errors in {len(sites)}", flush=True)
    return sites


def report(sites, S):
    W, R = [s for s in S if s["wrong"]], [s for s in S if not s["wrong"]]
    allw = [s for s in sites if s["wrong"]]
    print(f"\n1. target's P(T) / P(D), share of sites\n{'':34s}" + "".join(f"{n:>9s}" for n in NAMES) + "    n")
    for name, G in (("all failures", allw), ("matched failures", W), ("matched successes", R)):
        print(f"{name:34s}" + "".join(f"{v:9.2f}" for v in shares([s["ratio"] for s in G])) + f"  {len(G):4d}")
    print("\n2. probabilities, 25% / median / 75%")
    for name, G in (("matched failures", W), ("matched successes", R)):
        for k, what in (("tT", "target on T"), ("tD", "target on D"), ("dT", "drafter on T")):
            print(f"{name:18s} {what:14s} " + " / ".join(f"{v:.2f}" for v in quart([s[k] for s in G])))
    print(f"\n3. all failures: D is the target's 2nd choice {sum(s['tD_rank'] == 2 for s in allw) / len(allw):.2f}, "
          f"T is the drafter's 2nd choice {sum(s['dT_rank'] == 2 for s in allw) / len(allw):.2f}")
    for title, G in (("closest", sorted(allw, key=lambda s: s["ratio"])[:12]),
                     ("clearest", sorted(allw, key=lambda s: -s["ratio"])[:25])):
        print(f"\n{title} failures: ratio | context -> T / D")
        for s in G:
            print(f"{s['ratio']:9.1f} | {s['ctx'][-60:]!r} -> {s['T_txt']!r} / {s['D_txt']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.prompts, args.max_new, args.pairs = 6, 60, 30
    from transformers import AutoTokenizer

    dev, dt = device_and_dtype(args)
    tok = AutoTokenizer.from_pretrained(args.target)
    sites = collect(load(args.target, dev, dt), load(args.draft, dev, dt), tok, PROMPTS[: args.prompts], args.max_new,
                    dev)
    S = pair_up(sites, args.pairs)
    report(sites, S)
    path = Path("results") / f"exp138_{args.target.split('/')[-1]}{'_smoke' if args.smoke else ''}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"args": vars(args), "sites": sites}))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
