"""exp141: the exp140 question on DFlash's own failures, with the tokens that are really unverified there.

exp140 used a small autoregressive drafter that was never trained for its target. DFlash is trained for its target and
reads the target's features of all verified text. So its failures may be of another kind.

A block at anchor s gets real features before s and the token at s, and drafts s+1, s+2, ... in one pass. Its first
wrong token at p is a failure. The rows s..p-1 of the target (gap = p-s of them) are the work missing at that moment.
The target reads the true text up to p, and rows are forbidden to look at old text (first 3 template tokens stay):
  none      nothing forbidden
  last      only row p-1 is blind to text more than 64 tokens before p
  gap       the missing rows s..p-1 are blind to it
  gap low   the same, only in the lower half of the layers; gap high: the upper half
  near      all of the last 64 rows are blind to it: far text cannot reach the decision
  gap all   the missing rows see nothing before s at all, near or far
Three groups:  near is enough (T kept at "near") / waiting (lost there, kept at "gap") / fetched (lost at "gap" too).
Control: accepted tokens with the same gap and nearly the same drafter confidence.
Limits: forbidding attention is unusual input, the control shows its general cost; chat prompts and short answers, so
"far" is at most a few hundred tokens; the control tokens can come from the same blocks as the failures.

  python scripts/exp141_dflash_fetch.py --smoke
  python scripts/exp141_dflash_fetch.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp136_settle import PROMPTS, boot, device_and_dtype, encode, fmt  # noqa: E402

KEEP = 3
CONDS = ["none", "last", "gap", "gap low", "gap high", "near", "gap all"]


def free(dev):
    if dev == "mps":
        torch.mps.empty_cache()


class Blind:
    """gives every layer its own attention mask while .masks is set"""

    def __init__(self, model):
        self.masks = None
        for i, layer in enumerate(model.model.layers):
            layer.register_forward_pre_hook(self.hook(i), with_kwargs=True)

    def hook(self, i):
        def f(module, a, kw):
            return None if self.masks is None else (a, {**kw, "attention_mask": self.masks[i]})
        return f


def masks(p, gap, near, dt, dev):
    """additive masks for rows p-near..p-1 over columns 0..p-1: (lower half, upper half), [conditions, 1, near, p]"""
    lo = torch.finfo(dt).min
    base = torch.full((near, p), lo, dtype=dt, device=dev).triu(p - near + 1)
    out = []
    for half in ("low", "high"):
        m = base.repeat(len(CONDS), 1, 1, 1)
        for c, name in enumerate(CONDS):
            rows = {"none": 0, "last": 1, "near": near}.get(name, gap)
            if name in ("gap low", "gap high") and not name.endswith(half):
                rows = 0
            if rows:
                m[c, 0, near - rows:, KEEP:(p - gap if name == "gap all" else p - near)] = lo
        out.append(m)
    return out


@torch.inference_mode()
def draft_block(draft, target, feats, x, s):
    """drafter log-probabilities [block-1, V] for the block anchored at s"""
    B, dev = draft.block_size, x.device
    ids = torch.full((1, B), draft.mask_token_id, dtype=torch.long, device=dev)
    ids[0, 0] = x[s]
    h = draft(target_hidden=feats[:, :s], noise_embedding=target.model.embed_tokens(ids),
              position_ids=torch.arange(s + B, device=dev)[None], is_causal=False)
    return target.lm_head(h[:, 1 - B:])[0].float().log_softmax(-1).cpu()


def match(wrong, right, n, tol=0.03):
    """each failure with an unused accepted token of the same gap and nearly the same confidence"""
    random.Random(0).shuffle(wrong)
    random.Random(1).shuffle(right)
    used, out = set(), []
    for w in wrong:
        c = [(abs(r["conf"] - w["conf"]), i) for i, r in enumerate(right) if i not in used and r["gap"] == w["gap"]
             and (r["prompt"], r["p"]) != (w["prompt"], w["p"])]
        if c and min(c)[0] <= tol:
            used.add(min(c)[1])
            out += [w, right[min(c)[1]]]
        if len(out) >= 2 * n:
            break
    return out


@torch.inference_mode()
def collect(target, draft, tok, prompts, args, dev):
    from third_party.ddtree_official.model.utils import extract_context_feature

    texts, wrong, right, taus = [], {}, {}, []
    for pi, prompt in enumerate(prompts):
        ids = encode(tok, prompt).to(dev)
        n0 = ids.shape[1]
        x = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new, do_sample=False,
                            temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id or 0)[0]
        out = target(x[None], use_cache=False, output_hidden_states=True)
        feats = extract_context_feature(out.hidden_states, draft.target_layer_ids)
        best = out.logits[0].argmax(-1).tolist()
        texts.append(x)
        del out
        for s in range(n0, len(x) - 2, args.stride):
            lp = draft_block(draft, target, feats, x, s)
            top = lp.topk(2, -1)
            n = 0
            for j in range(min(len(lp), len(x) - 1 - s)):
                p, (a, b) = s + 1 + j, top.indices[j].tolist()
                T = int(x[p])
                site = {"prompt": pi, "p": p, "gap": p - s, "T": T, "D": a if a != T else b, "wrong": a != T,
                        "conf": float(top.values[j, 0].exp()), "dT": float(lp[j, T].exp())}
                if p - n0 > args.near and best[p - 1] == T:
                    (wrong if a != T else right).setdefault((pi, p) if a != T else (pi, p, p - s), site)
                if a != T:
                    break
                n += 1
            taus.append(n + 1)
        free(dev)
        print(f"[text] {pi + 1}/{len(prompts)}: {len(x) - n0} tokens, {len(wrong)} failures, tokens per block "
              f"{sum(taus) / len(taus):.2f}", flush=True)
    return texts, list(wrong.values()), list(right.values()), sum(taus) / len(taus)


@torch.inference_mode()
def read(target, S, texts, near, dev):
    """[sites, conditions, 3]: log P(T), log P(D), T is first. Only the last `near` rows are run again."""
    blind, L, dt = Blind(target), target.config.num_hidden_layers, target.get_input_embeddings().weight.dtype
    C = len(CONDS)
    out = torch.zeros(len(S), C, 3)
    old, now = None, -1
    for n, i in enumerate(sorted(range(len(S)), key=lambda i: S[i]["prompt"])):       # one text's cache at a time
        s = S[i]
        p, q = s["p"], s["p"] - near
        if s["prompt"] != now:
            old = None
            free(dev)
            old, now = DynamicCache(), s["prompt"]
            target.model(input_ids=texts[now][None], past_key_values=old, use_cache=True)
            old = [(l.keys, l.values) for l in old.layers]
        kv = DynamicCache()
        for l, (k, v) in enumerate(old):
            kv.update(k[:, :, :q].expand(C, -1, -1, -1), v[:, :, :q].expand(C, -1, -1, -1), l)
        low, high = masks(p, s["gap"], near, dt, dev)
        blind.masks = [low if l < L // 2 else high for l in range(L)]
        h = target.model(input_ids=texts[s["prompt"]][q:p][None].expand(C, -1), attention_mask=low, past_key_values=kv,
                         position_ids=torch.arange(q, p, device=dev)[None].expand(C, -1), use_cache=True)
        blind.masks = None
        lp = target.lm_head(h.last_hidden_state[:, -1]).float().cpu().log_softmax(-1)
        out[i] = torch.stack([lp[:, s["T"]], lp[:, s["D"]], (lp.argmax(-1) == s["T"]).float()], -1)
        if (n + 1) % 50 == 0:
            print(f"[read] {n + 1}/{len(S)}", flush=True)
    return out


def report(S, r):
    wrong = torch.tensor([s["wrong"] for s in S])
    group = torch.tensor([s["prompt"] for s in S])
    gap = torch.tensor([s["gap"] for s in S])
    ratio = (r[:, 0, 0] - r[:, 0, 1]).exp()
    clear = ratio >= 4
    c = {n: r[:, i, 2].bool() for i, n in enumerate(CONDS)}
    bar = lambda v, k: fmt(boot(v[k].float().tolist(), group[k].tolist()))
    f = wrong.nonzero()[:, 0]
    print(f"\n1. target's P(T) / P(D) at the failures: under 1.5x {(ratio[f] < 1.5).float().mean():.2f}, "
          f"4x or more {clear[f].float().mean():.2f}")
    print("\n2. share of sites where the target still picks T, 95% over prompts")
    print(f"{'':18s}   n  " + "".join(f"{n:>25s}" for n in CONDS))
    groups = [("clear failures", clear & wrong), ("clear accepted", clear & ~wrong), ("all failures", wrong),
              ("all accepted", ~wrong)]
    for name, k in groups:
        if k.any():
            print(f"{name:18s} {int(k.sum()):4d}  " + "".join(f"{bar(c[n], k):>25s}" for n in CONDS))
    parts = {"near is enough": c["near"], "waiting": ~c["near"] & c["gap"], "fetched": ~c["near"] & ~c["gap"]}
    print("\n3. three groups\n" + f"{'':28s}   n  " + "".join(f"{n:>25s}" for n in parts))
    rows = groups[:2] + [(f"{n}, gap {a}-{b}", k & (gap >= a) & (gap <= b)) for n, k in groups[:2]
                         for a, b in ((1, 2), (3, 5), (6, 15))]
    for name, k in rows:
        if k.any():
            print(f"{name:28s} {int(k.sum()):4d}  " + "".join(f"{bar(v, k):>25s}" for v in parts.values()))
    for name, v in parts.items():
        print(f"\n{name}, clear failures: gap | context -> T / D")
        for i in torch.nonzero(clear & wrong & v)[:12, 0].tolist():
            print(f"   {S[i]['gap']:2d} | {S[i]['ctx'][-70:]!r} -> {S[i]['T_txt']!r} / {S[i]['D_txt']!r}")


def run(target, draft, tok, prompts, args, dev):
    texts, wrong, right, tau = collect(target, draft, tok, prompts, args, dev)
    S = match(wrong, right, args.pairs)
    for s in S:
        s["ctx"] = tok.decode(texts[s["prompt"]][max(0, s["p"] - 40):s["p"]])
        s["T_txt"], s["D_txt"] = tok.decode([s["T"]]), tok.decode([s["D"]])
    print(f"[sites] {len(S) // 2} failures and as many accepted tokens, {tau:.2f} tokens per block", flush=True)
    return S, texts, read(target, S, texts, args.near, dev), tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-4B")
    ap.add_argument("--draft", default="z-lab/Qwen3-4B-DFlash-b16")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--near", type=int, default=64)
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.prompts, args.max_new, args.pairs = 3, 120, 20
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from third_party.ddtree_official.model.dflash import DFlashDraftModel

    dev, dt = device_and_dtype(args)
    tok = AutoTokenizer.from_pretrained(args.target)
    # device_map puts the weights straight on the device: no second copy in memory while loading
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=dt, attn_implementation="sdpa", device_map=dev).eval()
    draft = DFlashDraftModel.from_pretrained(args.draft, dtype=dt, attn_implementation="sdpa", device_map=dev).eval()
    if dev == "mps":
        print(f"[memory] {torch.mps.current_allocated_memory() / 1e9:.1f} GB of weights, recommended limit "
              f"{torch.mps.recommended_max_memory() / 1e9:.1f} GB", flush=True)
    S, _, r, tau = run(target, draft, tok, PROMPTS[: args.prompts], args, dev)
    report(S, r)
    path = Path("results") / f"exp141_{args.target.split('/')[-1]}{'_smoke' if args.smoke else ''}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"args": vars(args), "tau": tau, "conds": CONDS, "sites": S, "read": r.tolist()}))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
