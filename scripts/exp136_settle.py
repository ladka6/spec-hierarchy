"""Experiment 136: can the target settle an uncertain token while it reads it? (no training, runs on a laptop)

The drafter is unsure between T (what the target would write) and W (wrong). The target decides that token at position
p-1, in the SAME pass that reads position p. If the decision reaches position p before the last layer, an uncertain
input at p could end up on the true path by itself.

Sites: positions p in the target's own greedy text x where a small model of the same family is wrong and has the true
token as its second choice (--draft). With --draft none, W is the target's own second choice at p.

Inputs at position p (everything before p is the clean text):
  true    embedding of T
  wrong   embedding of W
  T.50 .. T.30   a mix with that share of T, the rest W (below 0.5 the drafter leans to the wrong token)
  blank   mean embedding of the vocabulary, rescaled to a normal norm
Contexts:
  own       the site's own context: the target knows the answer is T
  neutral   the same T / W pair at a site of ANOTHER prompt, where neither is the answer. Which token of a pair wins a
            mix by itself (norms, frequency) shows up here too, so only own - neutral counts as settling.
  cut       own context, but positions >= p cannot attend to p-1 in the upper half of the layers, where the decision
            is made. true / wrong are recomputed under the same cut. If settling comes from the decision at p-1, it
            must shrink here.
  cutall    the same cut in every layer (also hides what token p-1 is; true / wrong are recomputed under it too)

Score per layer l at position p, on the line between the two clean runs:
  s_l = <h_l(mix) - h_l(wrong), h_l(true) - h_l(wrong)> / |h_l(true) - h_l(wrong)|^2     0 = wrong path, 1 = true path
It starts at the share of T by construction. The smoke run (24 sites) looked like a winner-takes-all: 0.5 went up to the
true path, 0.3 went down to the wrong one. So the main table is how often a mix ends on the true side, by share of T: if
the context helps, the switch happens at a lower share in "own" than in "neutral".

Second question: does an earlier decision settle more? Decision depth of a site = first layer from which T stays above W
at p-1 (final norm + LM head on every layer). Sites are split into early / middle / late thirds. Sites also differ in how
sure the target is, so the table reports that next to it.

Not tested here: a real block drafter, its wrong tail after p, or any training. The positions after p get the true text,
which itself hints at T, so rows for p+1.. are an upper bound.

  python scripts/exp136_settle.py --smoke                                              # a few minutes, checks the setup
  python scripts/exp136_settle.py                                                      # Qwen3-1.7B, errors of Qwen3-0.6B
  python scripts/exp136_settle.py --target Qwen/Qwen3-0.6B --draft none                # small memory
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROMPTS = [
    "Natalia sold clips to 48 friends in April, and then half as many in May. How many clips did she sell altogether?",
    "A train travels 180 km in 2.5 hours. How far does it travel in 4 hours at the same speed? Explain each step.",
    "Tom has 3 boxes with 12 pencils each. He gives away 7 pencils and buys 2 more boxes. How many pencils does he have?",
    "Solve for x: 3x^2 - 12x + 9 = 0. Show your work.",
    "What is the sum of all positive divisors of 60? Explain.",
    "A rectangle has perimeter 46 and its length is 5 more than its width. Find its area.",
    "How many ways can 5 people sit in a row if two of them must sit together?",
    "A shop raises a price by 20% and then lowers it by 20%. What is the overall change? Explain.",
    "Write a Python function that returns the longest common prefix of a list of strings.",
    "Write a Python function that merges two sorted lists without using sort.",
    "Write a Python class for a stack with push, pop and a method that returns the minimum in O(1).",
    "Explain what this code does and fix the bug: def avg(xs): return sum(xs) / len(xs) - 1",
    "Write a SQL query that returns the three customers with the highest total order value.",
    "Write a bash one-liner that counts the number of lines in all .txt files in a directory tree.",
    "Write a JavaScript function that debounces another function, and explain how it works.",
    "Write a Python function that checks whether a string of brackets is balanced.",
    "Explain why the sky is blue to a ten year old.",
    "Compare living in a big city with living in a small village. Give a balanced view.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Give me a three day plan for visiting Istanbul for the first time.",
    "What are the main causes of the First World War? Keep it short.",
    "Write a polite email asking a professor for a one week extension on a report.",
    "Describe how a refrigerator works.",
    "What should I consider when choosing between a laptop and a desktop computer?",
    "Explain the difference between supervised and unsupervised learning with examples.",
    "Summarize the plot of a typical detective novel and explain why people enjoy them.",
    "List five healthy breakfast ideas and explain briefly why each one is healthy.",
    "How do vaccines work? Explain in simple terms.",
]
SHARES = (0.5, 0.45, 0.4, 0.35, 0.3)
MIXES = tuple(f"T.{int(100 * a)}" for a in SHARES) + ("blank",)
INPUTS = ("true", "wrong") + MIXES
CONTEXTS = ("own", "neutral", "cut", "cutall")


def device_and_dtype(args):
    dev = args.device or ("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[args.dtype]
    return dev, dt


def load(name, dev, dt):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(name, dtype=dt, attn_implementation="sdpa")
    return m.to(dev).eval().requires_grad_(False)


def encode(tok, prompt):
    if tok.chat_template:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    else:
        text = f"Question: {prompt}\nAnswer:"
    return tok(text, return_tensors="pt", add_special_tokens=not tok.chat_template).input_ids


class CutAttention:
    """While first is set: in layers >= first, the rows of the running pass (positions >= p) cannot see column p-1."""

    def __init__(self, model):
        self.first, self.p, self.calls = None, None, 0
        for i, layer in enumerate(model.model.layers):
            layer.register_forward_pre_hook(self.hook(i), with_kwargs=True)

    def hook(self, i):
        def f(module, a, kw):
            if self.first is None or i < self.first:
                return None
            m = kw.get("attention_mask")
            assert m is not None and m.dim() == 4, "the model did not pass the 4D mask to its layers"
            m = m.clone()
            m[..., self.p - 1] = torch.finfo(m.dtype).min
            self.calls += 1
            return a, {**kw, "attention_mask": m}
        return f


def read_prefix(model, prefix, B):
    """One pass over the clean text before p. -> KV cache repeated B times, states at p-1 of every layer"""
    from transformers import DynamicCache

    out = model.model(input_ids=prefix[None], past_key_values=DynamicCache(), use_cache=True, output_hidden_states=True)
    kv = out.past_key_values
    kv.batch_repeat_interleave(B)
    return kv, torch.stack([h[0, -1] for h in out.hidden_states])


def run(model, kv, p, mid, tail):
    """mid [B, H] embeddings at position p, then tail ids, on the prefix cache kv (left as it was).
    -> states [layers+1, B, 1+|tail|, H], logits"""
    emb = model.get_input_embeddings()
    B, dt, dev = mid.shape[0], emb.weight.dtype, emb.weight.device
    e = torch.cat([mid[:, None].to(dt), emb(tail)[None].expand(B, -1, -1)], 1)
    q = e.shape[1]
    m = torch.full((q, p + q), torch.finfo(dt).min, dtype=dt, device=dev).triu(p + 1)
    out = model.model(inputs_embeds=e, attention_mask=m[None, None].expand(B, 1, q, p + q), past_key_values=kv,
                      position_ids=torch.arange(p, p + q, device=dev)[None], output_hidden_states=True, use_cache=True)
    kv.crop(-q)
    return torch.stack([h.float() for h in out.hidden_states]), model.lm_head(out.last_hidden_state).float()


def score(hs):
    """[layers+1, positions, mixes]: 0 = on the wrong path, 1 = on the true path"""
    t, w = hs[:, 0], hs[:, 1]
    d = t - w
    return torch.stack([((hs[:, i] - w) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)
                        for i in range(2, len(INPUTS))], -1).cpu()


def inputs_at(emb, T, W, blank):
    t, w = emb[T].float(), emb[W].float()
    return torch.stack([t, w] + [a * t + (1 - a) * w for a in SHARES] + [blank])


@torch.inference_mode()
def find_sites(args, tok, target, draft, prompts, dev):
    sites, texts, stats = [], [], {"positions": 0, "wrong": 0, "second": 0}
    for pi, prompt in enumerate(prompts):
        ids = encode(tok, prompt).to(dev)
        n0 = ids.shape[1]
        x = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new, do_sample=False,
                            temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id or 0)[0]
        tp = torch.softmax(target(x[None], use_cache=False).logits[0].float(), -1)
        t2 = tp.topk(2, -1)
        d2 = draft(x[None], use_cache=False).logits[0].float().topk(2, -1).indices if draft is not None else None
        xl = x.tolist()
        texts.append(x)
        for p in range(n0 + 4, len(xl) - args.tail - 1):
            T = xl[p]
            if int(t2.indices[p - 1, 0]) != T:                      # batched / cached numerics can differ at near-ties
                continue
            stats["positions"] += 1
            if draft is None:
                W = int(t2.indices[p - 1, 1])
            else:
                W = int(d2[p - 1, 0])
                if W == T:
                    continue
                stats["wrong"] += 1
                if int(d2[p - 1, 1]) != T:
                    continue
                stats["second"] += 1
            sites.append({"prompt": pi, "p": p, "T": T, "W": W, "sure": float(tp[p - 1, T])})
        print(f"[text] {pi + 1}/{len(prompts)}: {len(xl) - n0} tokens, {len(sites)} candidate sites", flush=True)
    return sites, texts, stats


def boot(vals, groups, n=2000, seed=0):
    """mean and 95% interval, resampling prompts"""
    by = {}
    for v, g in zip(vals, groups):
        by.setdefault(g, []).append(v)
    if not by:
        return float("nan"), float("nan"), float("nan")
    s = torch.tensor([sum(v) for v in by.values()])
    c = torch.tensor([float(len(v)) for v in by.values()])
    i = torch.randint(len(s), (n, len(s)), generator=torch.Generator().manual_seed(seed))
    m = (s[i].sum(1) / c[i].sum(1)).sort().values
    return float(s.sum() / c.sum()), float(m[int(.025 * n)]), float(m[int(.975 * n)])


def fmt(t):
    return f"{t[0]:6.3f} [{t[1]:6.3f}, {t[2]:6.3f}]"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--draft", default="Qwen/Qwen3-0.6B", help="same tokenizer as the target, or 'none'")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--sites", type=int, default=300)
    ap.add_argument("--tail", type=int, default=3, help="true tokens after p, to see whether the settled state carries on")
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--smoke", action="store_true", help="Qwen3-0.6B, no drafter, few sites")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.smoke:
        args.target, args.draft, args.prompts, args.max_new, args.sites = "Qwen/Qwen3-0.6B", "none", 4, 60, 24
    from transformers import AutoTokenizer

    dev, dt = device_and_dtype(args)
    print(f"[setup] {args.target}, draft {args.draft}, {dev}, {args.dtype}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.target)
    target = load(args.target, dev, dt)
    draft = None if args.draft == "none" else load(args.draft, dev, dt)
    sites, texts, stats = find_sites(args, tok, target, draft, PROMPTS[: args.prompts], dev)
    del draft
    random.Random(0).shuffle(sites)
    sites = sites[: args.sites]
    assert len({s["prompt"] for s in sites}) >= 2, "need sites from at least two prompts"
    L = target.config.num_hidden_layers
    cut = CutAttention(target)
    B = len(INPUTS)
    emb = target.get_input_embeddings().weight
    blank = emb.float().mean(0)
    blank = blank * emb[: 20000].float().norm(dim=-1).median() / blank.norm()

    # check: the explicit mask gives the same prediction as the plain model
    s = sites[0]
    x = texts[s["prompt"]]
    kv, _ = read_prefix(target, x[: s["p"]], 1)
    _, lg = run(target, kv, s["p"], emb[s["T"]][None].float(), x[s["p"] + 1 : s["p"] + 1 + args.tail])
    ref = target(x[None, : s["p"] + 1 + args.tail], use_cache=False).logits[0, s["p"]:].float()
    same = (lg[0].argmax(-1) == ref.argmax(-1)).float().mean()
    print(f"[check] explicit mask against the plain model: same top-1 {float(same):.2f}, "
          f"max logit difference {float((lg[0] - ref).abs().max()):.3f}", flush=True)

    rng = random.Random(1)
    S = {k: [] for k in CONTEXTS}
    recs = []
    for i, s in enumerate(sites):
        x, p = texts[s["prompt"]], s["p"]
        mid, tail = inputs_at(emb, s["T"], s["W"], blank), x[p + 1 : p + 1 + args.tail]
        kv, h = read_prefix(target, x[:p], B)
        hs, lg = run(target, kv, p, mid, tail)
        S["own"].append(score(hs))
        top = lg[:, 0].argmax(-1).tolist()
        # decision depth at p-1: T above W with the final norm + LM head, from this layer to the end
        h = target.lm_head(torch.cat([target.model.norm(h[:-1]), h[-1:]]))
        ahead = ((h[:, s["T"]] - h[:, s["W"]]) > 0).tolist()
        depth = L
        while depth > 0 and ahead[depth - 1]:
            depth -= 1
        for name, first in (("cut", L // 2), ("cutall", 0)):
            cut.first, cut.p = first, p
            hs, _ = run(target, kv, p, mid, tail[:0])
            cut.first = None
            S[name].append(score(hs))
        o = rng.choice([q for q in sites if q["prompt"] != s["prompt"]])
        kv, _ = read_prefix(target, texts[o["prompt"]][: o["p"]], B)
        hs, _ = run(target, kv, o["p"], mid, tail[:0])
        S["neutral"].append(score(hs))
        recs.append({**s, "depth": depth / L, "top": top, "T_txt": tok.decode([s["T"]]), "W_txt": tok.decode([s["W"]])})
        if (i + 1) % 25 == 0:
            print(f"[sites] {i + 1}/{len(sites)}, {time.time() - t0:.0f}s", flush=True)
    assert cut.calls > 0, "the attention cut never ran"

    g = [r["prompt"] for r in recs]
    A = {k: torch.stack([v[:, :1] for v in S[k]])[:, :, 0] for k in CONTEXTS}       # [sites, layers+1, mixes] at p
    carry = torch.stack([v[-1] for v in S["own"]])                                  # [sites, 1+tail, mixes] last layer
    print(f"\n== {args.target}, {len(recs)} sites from {len(set(g))} prompts; {stats}")
    print(f"target's probability of T: mean {sum(r['sure'] for r in recs) / len(recs):.2f}; decision depth (share of the "
          f"layers): mean {sum(r['depth'] for r in recs) / len(recs):.2f}")
    print("\n1. Share of sites that end on the true side (last-layer score > 0.5), by share of T in the mix")
    print("  context | " + "  ".join(f"{m:>22s}" for m in MIXES))
    for k in CONTEXTS:
        print(f"  {k:7s} | " + "  ".join(fmt(boot((A[k][:, -1, j] > 0.5).float().tolist(), g)) for j in range(len(MIXES))))
    print("\n1b. Share of T at which a mix switches to the true side (half of the sites), linear between the tested shares")
    for k in CONTEXTS:
        f = [(A[k][:, -1, j] > 0.5).float().mean().item() for j in range(len(SHARES))]
        sw = next((SHARES[j] - (f[j] - 0.5) / (f[j] - f[j + 1]) * (SHARES[j] - SHARES[j + 1])
                   for j in range(len(SHARES) - 1) if f[j] >= 0.5 > f[j + 1]), None)
        print(f"  {k:7s} " + (f"{sw:.3f}" if sw else "above 0.50" if f[0] < 0.5 else "below 0.30"))
    print("\n1c. Median score at p by layer (0 = wrong path, 1 = true path)")
    show = [0, 2, 4, 5]
    print("layer | " + " | ".join(f"{MIXES[j]:>6s} " + "  ".join(f"{k:>7s}" for k in CONTEXTS) for j in show))
    for l in sorted({round(L * f / 8) for f in range(9)}):
        print(f"{l:5d} | " + " | ".join(" " * 7 + "  ".join(f"{A[k][:, l, j].median():7.2f}" for k in CONTEXTS) for j in show))
    clip = lambda v: v.clamp(-1, 2)                                 # noqa: E731  a few sites have tiny |true - wrong|
    print("\n2. Settling at the last layer: difference of scores, mean [95% interval over prompts]")
    for j, m in enumerate(MIXES):
        a = clip(A["own"][:, -1, j])
        print(f"  {m:6s} " + "   ".join(f"own - {k} {fmt(boot((a - clip(A[k][:, -1, j])).tolist(), g))}"
                                         for k in CONTEXTS[1:]))
    print("\n3. Next token after p, sites where the true and the wrong run disagree")
    dif = [r for r in recs if r["top"][0] != r["top"][1]]
    print(f"  {len(dif)} sites")
    for j, m in enumerate(MIXES):
        tr = [float(r["top"][j + 2] == r["top"][0]) for r in dif]
        wr = [float(r["top"][j + 2] == r["top"][1]) for r in dif]
        gd = [r["prompt"] for r in dif]
        print(f"  {m:6s} follows true {fmt(boot(tr, gd))}   follows wrong {fmt(boot(wr, gd))}")
    print("\n4. Does the state carry on? last-layer score at p, p+1, .. (true text after p, upper bound)")
    for j, m in enumerate(MIXES):
        print(f"  {m:6s} " + "  ".join(f"{carry[:, q, j].median():.2f}" for q in range(carry.shape[1])))
    print("\n5. Does an earlier decision settle more? own - neutral at the last layer, by decision depth")
    od = sorted(range(len(recs)), key=lambda i: recs[i]["depth"])
    n3 = len(od) // 3
    for name, idx in (("early", od[:n3]), ("middle", od[n3 : 2 * n3]), ("late", od[2 * n3 :])):
        gi = [g[i] for i in idx]
        d = clip(A["own"][idx, -1]) - clip(A["neutral"][idx, -1])
        print(f"  {name:6s} depth {sum(recs[i]['depth'] for i in idx) / len(idx):.2f}  target sure "
              f"{sum(recs[i]['sure'] for i in idx) / len(idx):.2f}   T.50 {fmt(boot(d[:, 0].tolist(), gi))}   "
              f"T.40 {fmt(boot(d[:, 2].tolist(), gi))}")
    name = args.out or "exp136_" + args.target.split("/")[-1] + ("_smoke" if args.smoke else "")
    path = Path("results") / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"args": vars(args), "stats": stats, "sites": recs,
                                "carry": carry.tolist(), **{k: v.tolist() for k, v in A.items()}}))
    print(f"\nsaved {path}   [done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
