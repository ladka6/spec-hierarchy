"""Exploratory b16 rollout diagnostics. Scores exclude all supplied corrections.
A full block advances 15, with no free bonus. Every arm starts with original
DFlash. Frozen arms keep exactly the features before the initial anchor.
Only the fixed-stride survival test uses no oracle tokens after the start.
"""
import argparse, hashlib, json, random, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
LAGS = (0, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96)
ARMS = ('orig', 'lag', 'fresh', 'cap16')
STEPS = (2, 4, 8, 15)
ROUNDS = 8
SPAN = 15 * (ROUNDS + 1)


def starts(lo, bad):
    # bad[j] flags a disagreement in the prediction of token j+1.
    prefix = [0]
    for flag in bad:
        prefix.append(prefix[-1] + int(flag))
    return [s for s in range(max(lo, 18), len(bad)-SPAN+1)
            if prefix[s+SPAN] == prefix[s]]


def measure(s, score):
    first = score('orig', s, 0)
    loops = {}
    for arm in ARMS:
        a = s + min(first+1, 15)
        steps = []
        for _ in range(ROUNDS):
            distance = a-s
            g = {'orig': distance, 'lag': distance, 'fresh': 0,
                 'cap16': min(distance, 16)}[arm]
            m = score('orig' if arm == 'orig' else 'lag', a, g)
            steps.append(dict(distance=distance, lag=g, matches=m, supplied=int(m<15)))
            a += min(m+1, 15)
        loops[arm] = steps
    # Hold the prediction position and tokens fixed. Only feature coverage changes.
    sweep = {model: [score(model, s+96, g) for g in LAGS] for model in ('orig','lag')}
    # Same eight positions for both drafters. Truth is supplied between probes.
    fixed = {model: [score(model, s+j, j) for j in range(12,97,12)] for model in sweep}
    # Until the first error the replay prefix equals the actual generated prefix.
    # After an error no later token can extend the exact accepted prefix.
    free = {}
    for k in STEPS:
        kept = []
        for j in range(ROUNDS):
            m = score('lag' if j else 'orig', s+j*k, j*k)
            kept.append(min(m,k))
            if m < k:
                break
        free[str(k)] = kept
    return dict(s=s, first=first, loops=loops, sweep=sweep, fixed=fixed, free=free)


def summarize(rows):
    print('Exploratory, training overlap unknown. Matches exclude oracle tokens.')
    print('Windows',len(rows),'prompts',len(set(r['prompt'] for r in rows)))
    print('Common first block', round(mean(r['first'] for r in rows),3))
    def avg(v):
        return round(mean(v),3)
    for arm in ARMS:
        steps = list(zip(*(r['loops'][arm] for r in rows)))
        print(arm,'oracle rounds 1..8')
        for label, fn in [('distance',lambda x:x['distance']),('matches',lambda x:x['matches']),
                          ('first accuracy',lambda x:int(x['matches']>0))]:
            print(label,[avg(fn(x) for x in group) for group in steps])
    for key,grid in [('fixed',list(range(12,97,12))),('sweep',LAGS)]:
        print(key,'lag',grid)
        for model in ('orig','lag'):
            columns = list(zip(*(r[key][model] for r in rows)))
            print(model,'matches',list(map(avg,columns)))
            print(model,'first accuracy',[avg(int(m>0) for m in col) for col in columns])
    for k in STEPS:
        counts = [sum(r['free'][str(k)]) for r in rows]
        print('No correction, stride',k,'survival through rounds 1..8',
              [avg(int(c>=k*j) for c in counts) for j in range(1,ROUNDS+1)],
              'mean total matches',[avg(min(c,k*j) for c in counts) for j in range(1,ROUNDS+1)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True)
    p.add_argument('--lag',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--per-seq',type=int,default=6)
    p.add_argument('--seqs',type=int,default=48)
    args=p.parse_args()
    args.max_len=1024
    import torch
    from dflash.model import extract_context_feature
    from exp107_lift_diag import load_seqs
    from exp27_refresh import blocks_logits, matched
    from hspec.models import load_draft, load_target
    data=load_seqs(args)[:args.seqs]
    target=load_target('Qwen/Qwen3-8B','cuda')
    models={k:load_draft(v,'cuda') for k,v in [('orig','z-lab/Qwen3-8B-DFlash-b16'),('lag',args.lag)]}
    lids=list(models['orig'].target_layer_ids)
    if any(m.block_size!=16 or list(m.target_layer_ids)!=lids for m in models.values()):
        raise ValueError('Expected matching b16 taps')
    rows=[]
    audit=Counter()
    with torch.inference_mode():
        for i,(ids,n) in enumerate(data):
            lo=max(n,18)
            if len(ids)<=lo+SPAN:
                audit['short_sequences']+=1
                continue
            x=ids.cuda()
            y=ids.tolist()
            prompt=hashlib.sha256(str(y[:n]).encode()).hexdigest()
            hs=target(x[None],output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
            feats=extract_context_feature(hs,lids)
            greedy=[]
            for j in range(lo,len(y)-1,64):
                greedy.extend(target.lm_head(hs[-1][0,j:min(j+64,len(y)-1)]).argmax(-1).tolist())
            del hs
            bad=[a!=b for a,b in zip(greedy,y[lo+1:],strict=True)]
            pool=starts(lo,[False]*lo+bad)
            audit.update(checked=len(bad),mismatches=sum(bad),possible=len(y)-lo-SPAN,valid=len(pool))
            @lru_cache(None)
            def score(model,a,g):
                assert 0<=g<=a and a+15<len(y)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=blocks_logits(models[model],target,feats[:,:a-g],x[:a+1],[(a,g)],16)
                return matched(z[0].argmax(-1).tolist(),y[a+1:a+16])
            for s in random.Random(129+i).sample(pool,min(args.per_seq,len(pool))):
                rows.append(dict(seq=i,prompt=prompt,**measure(s,score)))
            score.cache_clear()
            del feats
            print('Sequence',i+1,'of',len(data),'windows so far',len(rows),flush=True)
    print('Greedy audit',dict(audit))
    if not rows:
        raise ValueError('No valid 135-token windows')
    Path(args.out).write_text(json.dumps(dict(config=vars(args),lags=LAGS,audit=audit,
        training_overlap='unknown',rows=rows)))
    summarize(rows)

if __name__=='__main__':
    main()
