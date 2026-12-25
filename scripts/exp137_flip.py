"""Experiment 137: does the target first make the drafter's mistake, and when does it show? (no training of any model)

exp136 (Qwen3-1.7B, errors of Qwen3-0.6B): a mix of the true token T and the wrong token W goes to whichever has the
larger share, and the site's own context pulls slightly towards W. T overtakes W for good only at 0.74 of the depth.

Part 1, the flip. At p-1 (where the target decides position p), by layer: how often is T ahead of the drafter's wrong
token W (final norm + LM head)? If the target's middle layers side with W, the drafter's error is what the target itself
would say at a smaller depth. Two references:
  neutral   the same T / W pair read at a site of another prompt: removes tokens that lead everywhere
  right     sites where the drafter is right, T against the drafter's second choice

Part 2, when does an error show? The drafter's path: clean text up to p-1, its token at p, then its own greedy
continuation. A linear probe on ONE state of the target separates "the token at p is wrong" from "it is right", by layer and
by position: -1 = before the drafted token is read, 0 = the drafted token, +1.. = later drafted tokens. Wrong and right
sites are paired by the drafter's confidence, so confidence alone is at chance and anything above 0.5 is new information.
  drafter   the same probe on the drafter's own last state at p-1
  layer 0 at position 0 is the token's embedding: what the token's identity alone gives away
Probes: ridge on standardised states, 5 folds split by PROMPT. "lens" needs no probe: minus the log-probability of the
drafted token at p-1, read from that layer.

Limits: a small autoregressive drafter, not a block drafter; teacher-forced sites; one model pair; the raw lens is
unreliable in early layers, so read Part 1 against its two references.

  python scripts/exp137_flip.py --smoke
  python scripts/exp137_flip.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp136_settle import PROMPTS, boot, device_and_dtype, encode, fmt, load  # noqa: E402


def auroc(score, label):
    """P(score of a wrong site > score of a right site), ties count half"""
    s, inv = score.unique(return_inverse=True)
    n = torch.bincount(inv, minlength=len(s)).double()
    rank = (n.cumsum(0) - (n - 1) / 2)[inv]
    a = int(label.sum())
    b = len(label) - a
    return float((rank[label].sum() - a * (a + 1) / 2) / (a * b)) if a and b else float("nan")


def auroc_ci(score, label, groups, n=300, seed=0):
    g = torch.tensor(groups)
    ids = g.unique()
    where = [torch.nonzero(g == i)[:, 0] for i in ids]
    gen = torch.Generator().manual_seed(seed)
    v = []
    for _ in range(n):
        i = torch.cat([where[k] for k in torch.randint(len(ids), (len(ids),), generator=gen).tolist()])
        v.append(auroc(score[i], label[i]))
    v = torch.tensor([a for a in v if a == a]).sort().values
    return auroc(score, label), float(v[int(.025 * len(v))]), float(v[int(.975 * len(v))])


def probe(X, label, folds, lam=1.0):
    """held-out scores of a ridge classifier (dual form, penalty lam * number of dimensions), one fold at a time"""
    y = label.float() * 2 - 1
    out = torch.zeros(len(y))
    for f in folds.unique():
        te, tr = folds == f, folds != f
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-4)
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        K = A @ A.T / A.shape[1]
        w = torch.linalg.solve(K + lam * torch.eye(len(K)), y[tr] - y[tr].mean())
        out[te] = B @ (A.T @ w) / A.shape[1]
    return out


@torch.inference_mode()
def collect(args, tok, target, draft, prompts, dev):
    """every position of the target's greedy text: right or wrong for the drafter"""
    sites, texts, dstate = [], [], []
    for pi, prompt in enumerate(prompts):
        ids = encode(tok, prompt).to(dev)
        n0 = ids.shape[1]
        x = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new, do_sample=False,
                            temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id or 0)[0]
        tt = target(x[None], use_cache=False).logits[0].argmax(-1).tolist()
        d = draft(x[None], use_cache=False, output_hidden_states=True)
        top = torch.softmax(d.logits[0].float(), -1).topk(2, -1)
        val, idx = top.values.tolist(), top.indices.tolist()
        dstate.append(d.hidden_states[-1][0].float().cpu())
        texts.append(x)
        for p in range(n0 + 4, len(x) - 1):
            T = int(x[p])
            if tt[p - 1] == T:
                a, b = idx[p - 1]
                sites.append({"prompt": pi, "p": p, "T": T, "D": a, "other": a if a != T else b, "wrong": a != T,
                              "conf": val[p - 1][0]})
        print(f"[text] {pi + 1}/{len(prompts)}: {len(x) - n0} tokens, {sum(s['wrong'] for s in sites)} errors in "
              f"{len(sites)} positions", flush=True)
    return sites, texts, dstate


def pair_up(sites, n, tol=0.02):
    """each wrong site with an unused right site of nearly the same drafter confidence"""
    wrong = [s for s in sites if s["wrong"]]
    right = [s for s in sites if not s["wrong"]]
    random.Random(0).shuffle(wrong)
    random.Random(1).shuffle(right)
    used, out = set(), []
    for w in wrong:
        c = [(abs(r["conf"] - w["conf"]), i) for i, r in enumerate(right) if i not in used]
        if c and min(c)[0] <= tol:
            used.add(min(c)[1])
            out += [w, right[min(c)[1]]]
        if len(out) >= 2 * n:
            break
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--after", type=int, default=3, help="drafted tokens after p")
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.smoke:
        args.prompts, args.max_new, args.pairs = 6, 60, 30
    from transformers import AutoTokenizer

    dev, dt = device_and_dtype(args)
    print(f"[setup] {args.target}, draft {args.draft}, {dev}, {args.dtype}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.target)
    target, draft = load(args.target, dev, dt), load(args.draft, dev, dt)
    sites, texts, dstate = collect(args, tok, target, draft, PROMPTS[: args.prompts], dev)
    err = sum(s["wrong"] for s in sites) / len(sites)
    S = pair_up(sites, args.pairs)
    L, K = target.config.num_hidden_layers, args.after
    head = target.lm_head.weight
    H, lens, dH = [], [], []
    for i, s in enumerate(S):
        x, p = texts[s["prompt"]], s["p"]
        path = torch.cat([x[:p], torch.tensor([s["D"]], device=dev)])
        for _ in range(K):                                         # the drafter's own greedy continuation
            path = torch.cat([path, draft(path[None], use_cache=False, logits_to_keep=1).logits[0, -1:].argmax(-1)])
        hs = target.model(input_ids=path[None], use_cache=False, output_hidden_states=True).hidden_states
        H.append(torch.stack([h[0, p - 1 :] for h in hs]).to(torch.float32).half().cpu())
        z = torch.stack([h[0, p - 1] for h in hs])
        z = torch.cat([target.model.norm(z[:-1]), z[-1:]])
        lens.append(-torch.log_softmax(target.lm_head(z).float(), -1)[:, s["D"]].cpu())
        H[-1] = (H[-1], z.float().cpu())
        dH.append(dstate[s["prompt"]][p - 1])
        if (i + 1) % 50 == 0:
            print(f"[sites] {i + 1}/{len(S)}, {time.time() - t0:.0f}s", flush=True)
    Z = torch.stack([h[1] for h in H])                             # [sites, layers+1, d] normed states at p-1
    H = torch.stack([h[0] for h in H])                             # [sites, layers+1, 1+1+K, d]
    lens, dH = torch.stack(lens), torch.stack(dH)
    lab = torch.tensor([s["wrong"] for s in S])
    g = [s["prompt"] for s in S]
    conf = torch.tensor([s["conf"] for s in S])
    layers = sorted({round(L * f / 14) for f in range(15)})
    print(f"\n== {args.target}, drafter {args.draft}: {len(S) // 2} pairs from {len(set(g))} prompts; error rate of the "
          f"drafter {err:.3f}; confidence wrong {conf[lab].mean():.2f} / right {conf[~lab].mean():.2f}")

    W = head[torch.tensor([s["T"] for s in S], device=dev)].float().cpu() - \
        head[torch.tensor([s["other"] for s in S], device=dev)].float().cpu()                       # T minus the other token
    rng = random.Random(2)
    other = torch.tensor([rng.choice([j for j in range(len(S)) if g[j] != g[i]]) for i in range(len(S))])
    own = torch.einsum("sld,sd->sl", Z, W) > 0
    neu = torch.einsum("sld,sd->sl", Z[other], W) > 0
    print("\n1. Share of sites where the target has T ahead, at p-1, by layer")
    print("layer |  drafter wrong: T over its token W     same pairs, neutral text   |  drafter right: T over its 2nd choice")
    gw, gr = [a for a, b in zip(g, lab.tolist()) if b], [a for a, b in zip(g, lab.tolist()) if not b]
    for l in layers:
        print(f"{l:5d} |  {fmt(boot(own[lab][:, l].float().tolist(), gw))}            "
              f"{fmt(boot(neu[lab][:, l].float().tolist(), gw))}    |  {fmt(boot(own[~lab][:, l].float().tolist(), gr))}")

    ps = sorted(set(g))
    random.Random(3).shuffle(ps)
    folds = torch.tensor([ps.index(a) % min(5, len(ps)) for a in g])
    print("\n2. AUROC for 'the drafted token at p is wrong' (0.5 = chance; pairs share the drafter's confidence)")
    print(f"  drafter's confidence {auroc(-conf, lab):.3f}    drafter's own state "
          f"{fmt(auroc_ci(probe(dH, lab, folds), lab, g))}")
    names = ["-1", "0"] + [f"+{k}" for k in range(1, K + 1)]
    print("layer | lens at -1 | probe at position " + "  ".join(f"{n:>5s}" for n in names))
    table, keep = [], {}
    for l in layers:
        row = []
        for q in range(len(names)):
            sc = probe(H[:, l, q].float(), lab, folds)
            keep[(l, q)] = sc
            row.append(auroc(sc, lab))
        table.append({"layer": l, "lens": auroc(lens[:, l], lab), "probe": row})
        print(f"{l:5d} |    {table[-1]['lens']:.3f}   |                   " + "  ".join(f"{v:.3f}" for v in row), flush=True)
    print("  intervals over prompts:")
    for l in (layers[len(layers) // 4], layers[len(layers) // 2], layers[3 * len(layers) // 4], layers[-1]):
        for q in (0, 1, len(names) - 1):
            print(f"    layer {l:2d}, position {names[q]:>2s}: {fmt(auroc_ci(keep[(l, q)], lab, g))}")
    sh = lab[torch.randperm(len(lab), generator=torch.Generator().manual_seed(0))]
    print(f"  check, shuffled labels, last layer, position -1: {auroc(probe(H[:, -1, 0].float(), sh, folds), sh):.3f} (chance)")

    name = args.out or "exp137_" + args.target.split("/")[-1] + ("_smoke" if args.smoke else "")
    path = Path("results") / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"args": vars(args), "error_rate": err, "detect": table, "own": own.tolist(),
                                "neutral": neu.tolist(), "sites": [{**s, "T_txt": tok.decode([s["T"]]),
                                "D_txt": tok.decode([s["D"]]), "ctx": tok.decode(texts[s["prompt"]][max(0, s["p"] - 30) : s["p"]])}
                                                                   for s in S]}))
    print(f"\nsaved {path}   [done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
