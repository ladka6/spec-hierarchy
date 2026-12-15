"""Run from llama-ee-numbers (cf7b542). No training or verification timing.
python scripts/exp127_boundary.py --replay results/exp117_29654683/exp117_qwen3.json
python scripts/exp127_boundary.py --data /path/to/hspec_lagft/data --out paired.json
Use --draft /path/to/drafter_lag16_fp32 for the lag checkpoint on the same split.
"""
import argparse, json, random, sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def replay(d):
    c = d['chain']
    for r in d['rows']:
        if r['anchors'] != 'all errors':
            continue
        n = v = 0
        for key, name in [('fix','plain'),('masked','masked'),('m top-3','any of 3')]:
            count = r['n'] * r[key]
            gain = d['n']['used'] * (c[name+' '+r['features']] - c['one block'])
            assert abs(count-round(count)) < 1e-6 and abs(gain-round(gain)) < 1e-6
            count, gain = round(count), round(gain)
            assert gain-v >= count-n > 0
            print(r['features'], name, 'covered', count, 'gain', gain,
                  'per hit', round(gain/count,3), 'new hits', count-n,
                  'per new hit', round((gain-v)/(count-n),3))
            n,v = count,gain

def score(s, y, predict):
    # predict(anchor, feature-prefix length); y begins immediately AFTER s.
    def lcp(a,b):
        return next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
    first = predict(s,s)
    e = lcp(first,y)
    if e == len(first):
        return dict(e=e,clean=True)
    a = s+e+1   # the oracle replacement is now the anchor, no feature for it
    out = dict(e=e,clean=False)
    for k,end in [('none',s),('real',a)]:
        tail = predict(a,end)
        out[k] = lcp(tail,y[e+1:])
    out['delta'] = out['real']-out['none']
    return out

def summary(rows):
    for group,keep in [('all errors',lambda e: True),('initial',lambda e:e==0),
                       ('later',lambda e:e>0)]:
        clusters = defaultdict(list)
        for r in rows:
            if not r['clean'] and keep(r['e']):
                clusters[r['prompt']].append(r)
        if not clusters:
            continue
        vals = list(clusters.values())
        n = sum(map(len,vals))
        pairs = [(sum(r['delta'] for r in g),len(g)) for g in vals]
        means = {k:sum(r[k] for g in vals for r in g)/n for k in ('real','none','delta')}
        # Matched suffix tokens only. Neither arm counts the supplied anchor or bonus.
        means['ratio'] = means['none']/means['real'] if means['real'] else None
        rng = random.Random(7)
        boots = []
        if len(vals)>1:
            for _ in range(3000):
                p = rng.choices(pairs,k=len(pairs))
                boots.append(sum(x for x,_ in p)/sum(y for _,y in p))
            boots.sort()
        print(group, 'errors',n,'prompts',len(vals),means,'95% paired prompt bootstrap',
              (boots[75],boots[2924]) if boots else 'unavailable')

def run(args):
    import torch, hashlib
    from dflash.model import extract_context_feature
    from exp27_refresh import blocks_logits
    from exp111_tap_importance import val_split
    from hspec.models import load_draft, load_target
    if args.cache:
        if args.draft != 'z-lab/Qwen3-8B-DFlash-b16':
            raise ValueError('Cache split cannot establish lag checkpoint holdout')
        from exp107_lift_diag import load_seqs
        args.max_len = 1024
        data = [dict(ids=x,n_prompt=n) for x,n in load_seqs(args)[:48]]
        print('Exploratory cache sample, not the lag validation split:',len(data))
    else:
        data = val_split(args.data,48,1024,0)
    if not args.cache and len(data)!=48:
        raise ValueError('Expected the original train_lag validation split')
    target = load_target('Qwen/Qwen3-8B', 'cuda')
    draft = load_draft(args.draft,'cuda')
    b = draft.block_size
    candidates = [(i,s) for i,d in enumerate(data)
                  for s in range(max(int(d['n_prompt']),18),len(d['ids'])-2*b)]
    random.Random(1).shuffle(candidates)
    groups = defaultdict(list)
    for i,s in candidates[:args.anchors]:
        groups[i].append(s)
    if not groups:
        raise ValueError('No valid anchors')
    rows = []
    audit = dict(checked=0, mismatches=0, excluded=0)
    with torch.inference_mode():
        for i,starts in groups.items():
            d = data[i]
            x = d['ids'].long().cuda()
            ids = x.tolist()
            prompt = hashlib.sha256(str(ids[:int(d['n_prompt'])]).encode()).hexdigest()
            hs = target(x[None],output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
            feats = extract_context_feature(hs,list(draft.target_layer_ids))
            # logits[t] predicts ids[t+1]. Check every token that either block could score.
            if args.cache:
                lo = min(starts)
                end = max(starts) + 2*(b-1)
                greedy = []
                for j in range(lo,end,64):
                    greedy.extend(target.lm_head(hs[-1][0,j:min(j+64,end)]).argmax(-1).tolist())
                bad = [u != v for u,v in zip(greedy,ids[lo+1:end+1],strict=True)]
                audit['checked'] += len(bad)
                audit['mismatches'] += sum(bad)
                valid = [s for s in starts if not any(bad[s-lo:s-lo+2*(b-1)])]
                audit['excluded'] += len(starts)-len(valid)
                starts = valid
            del hs
            def predict(a,end):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z = blocks_logits(draft,target,feats[:,:end],x[:a+1],[(a,a-end)],b)
                    return z[0].argmax(-1).tolist()
            for s in starts:
                rows.append(dict(prompt=prompt,seq=i,s=s,**score(s,ids[s+1:],predict)))
            del feats
            print("Sequences processed", len({r["seq"] for r in rows}), "/", len(groups), flush=True)
    print('Greedy cache audit:', audit if args.cache else 'not requested')
    if not rows:
        raise ValueError('No valid windows after Qwen3-8B greedy audit. Check cache source.')
    Path(args.out).write_text(json.dumps(dict(config=vars(args),audit=audit,rows=rows),indent=2))
    summary(rows)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--data')
    source.add_argument('--cache')
    p.add_argument('--draft',default='z-lab/Qwen3-8B-DFlash-b16')
    p.add_argument('--anchors',type=int,default=2000)
    p.add_argument('--out',default='exp127.json')
    a = p.parse_args()
    if a.replay:
        replay(json.loads(Path(a.replay).read_text()))
    elif a.data or a.cache:
        run(a)
    else:
        p.error('supply --data, --cache or --replay')
