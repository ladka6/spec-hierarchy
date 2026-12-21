"""Linear greedy restart oracles. No transition inserts a target token."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
from statistics import mean

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exp130 import TARGET, DRAFT, digest, read_split, starts

N = 8
B = 15


def decode(raw, rejected, truth):
    # Only the first position is masked. All remaining logits are unchanged.
    top, tail, confidence = raw
    first = next(t for t in top if t not in rejected)
    draft = [first] + tail
    e = next((i for i in range(B) if draft[i] != truth[i]), B)
    return e, draft[e] if e < B else None, confidence


def oracle(probe, earlier, mask, budget=N):
    # State is a valid prefix length and known wrong alternatives at its end.
    # Hindsight can stop at any point. Paths store retained lengths per transition.
    frontier = {(0, ()): ()}
    best, path = -1, ()
    scores, paths, calls = [], [], []
    for depth in range(budget):
        nxt = {}
        for (pos,bans), history in frontier.items():
            e,wrong,_ = probe(depth == 0,pos,bans)
            if pos+e > best:
                best, path = pos+e, history
            if depth+1 == budget:
                continue
            if earlier:
                for k in range(1,e):
                    nxt.setdefault((pos+k,()),history+(k,))
            if mask and wrong is not None:
                # A zero-length retry retains previous rejections, no cycling.
                excluded = tuple(sorted((bans if e==0 else ())+(wrong,)))
            else:
                excluded = ()
            if e or mask or depth==0:
                nxt.setdefault((pos+e,excluded),history+(e,))
        scores.append(best)
        paths.append(path)
        calls.append(len(path)+1)
        frontier = nxt
    return dict(matches=scores, cuts=paths, used=calls)


def confidence_policy(probe, budget=N):
    # The cut is chosen without labels. On a late cut the eventual prefix
    # is already fixed. All later calls are still charged in a fixed budget.
    pos, failed = 0, None
    scores, cuts = [], []
    for j in range(budget):
        if failed is not None:
            scores.append(failed)
            continue
        e,_,cut = probe(j==0,pos,())
        scores.append(pos+e)
        cut = max(1,cut)
        cuts.append(cut)
        if cut > e:
            failed = pos+e
        pos += cut
    return dict(matches=scores,cuts=cuts)


def study(probe):
    result = {'confidence':confidence_policy(probe)}
    for earlier,name in [(False,'exact'),(True,'optimal')]:
        for mask in (False,True):
            result[name+('_reject' if mask else '')] = oracle(probe,earlier,mask)
    return result


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['prompt']].append(r)
    print('Windows',len(rows),'prompts',len(groups),'common first',mean(r['first'] for r in rows))
    for arm in ('16','96'):
        print('Arm',arm,'mean matches at budgets 1,2,3,4,6,8')
        for mode in ('frozen','fresh'):
            for key in rows[0][arm][mode]:
                curves=[r[arm][mode][key]['matches'] for r in rows]
                print(mode,key,[round(mean(v[j-1] for v in curves),3) for j in (1,2,3,4,6,8)])
        for j in (2,4,8):
            for label,x,y in [('earlier','frozen optimal','frozen exact'),
                              ('reject','frozen exact_reject','frozen exact'),
                              ('features','fresh optimal','frozen optimal'),
                              ('joint','fresh optimal_reject','frozen exact')]:
                def value(r,key):
                    mode,policy=key.split()
                    return r[arm][mode][policy]['matches'][j-1]
                diffs=[mean(value(r,x)-value(r,y) for r in rs) for rs in groups.values()]
                rng=random.Random(131)
                boot=sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(2000))
                print(f'{j} {label} equal-prompt gain {mean(diffs):.3f} CI [{boot[50]:.3f},{boot[1949]:.3f}]')


def run(root,out):
    import torch
    from exp27_refresh import blocks_logits
    from dflash.model import extract_context_feature
    from hspec.models import load_target,load_draft
    src=json.loads((root/'paired.json').read_text())
    data=read_split(root,'test')
    if digest(data)!=src['test_hash']:
        raise ValueError('Exp130 test hash changed')
    selected=defaultdict(list)
    for row in src['rows']:
        selected[row['prompt']].append(row)
    target=load_target(TARGET)
    models={k:load_draft(v) for k,v in [('orig',DRAFT),('16',str(root/'lag16')),('96',str(root/'lag96'))]}
    lids=list(models['orig'].target_layer_ids)
    if any(m.block_size!=16 or list(m.target_layer_ids)!=lids for m in models.values()):
        raise ValueError('Mismatched taps')
    rows=[]
    with torch.inference_mode():
        for lo,y in data:
            prompt=digest(y[:lo])
            if prompt not in selected:
                continue
            x=torch.tensor(y,device='cuda')
            hs=target(x[None], output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
            feats=extract_context_feature(hs,lids)
            greedy=[]
            for j in range(lo,len(y)-1,64):
                greedy.extend(target.lm_head(hs[-1][0,j:min(j+64,len(y)-1)]).argmax(-1).tolist())
            del hs
            valid=set(starts(lo,[False]*lo+[a!=b for a,b in zip(greedy,y[lo+1:],strict=True)]))

            @lru_cache(None)
            def raw(model,a,end):
                assert lo<=end<=a and a+B<len(y)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=blocks_logits(models[model],target,feats[:,:end],x[:a+1],[(a,a-end)],16)[0].float()
                ids=z.argmax(-1)
                # Repeated argmax uses the same tie rule as ordinary greedy decoding.
                cut=next((k for k,p in enumerate(z.softmax(-1).amax(-1).tolist()) if p<0.5),B)
                first=z[0].clone()
                top=[]
                for _ in range(N+1):
                    token=first.argmax()
                    top.append(token)
                    first[token]=-torch.inf
                return torch.stack(top).tolist(),ids[1:].tolist(),cut

            for old in selected[prompt]:
                s=old['s']
                if s not in valid:
                    raise ValueError(f'Greedy audit changed at {prompt}/{s}')
                row=dict(s=s,prompt=prompt,first=old['16']['first'])
                for arm in ('16','96'):
                    row[arm]={}
                    for mode in ('frozen','fresh'):
                        def probe(initial,pos,bans):
                            a=s+pos
                            logits=raw('orig' if initial else arm,a,s if mode=='frozen' else a)
                            return decode(logits,bans,y[a+1:a+16])
                        if probe(True,0,())[0]!=row['first']:
                            raise ValueError('Exp130 first block mismatch')
                        result=study(probe)
                        if mode=='frozen':
                            for k,curve in old[arm]['terminal'].items():
                                # The best safe restart can always stop before a late cut.
                                if any(v>u for v,u in zip(curve,result['optimal']['matches'],strict=True)):
                                    raise ValueError(f'Fixed stride {k} exceeds oracle, check checkpoints')
                        row[arm][mode]=result
                rows.append(row)
            print('Scored',len(rows),'/',len(src['rows']),'windows',flush=True)
            raw.cache_clear()
            del feats
    if len(rows)!=len(src['rows']) or not rows:
        raise ValueError('Missing paired windows')
    out.write_text(json.dumps(dict(source_hash=digest(src),rows=rows)))
    summarize(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    run(args.root,args.out)
