"""Exploratory paired continuation study. Never infer training disjointness from a greedy audit."""
import argparse, hashlib, json, random, sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def pairs(rows):
    # Draw without replacement from audited starts in this sequence. A random
    # position can itself be an error. Conditioning on success would bias it.
    rng=random.Random(128)
    pool=sorted(r['s'] for r in rows)
    cases=[r for r in rows if not r['clean']]
    rng.shuffle(pool)
    return [(r,t,r['e']+1) for r,t in zip(cases,pool)]

def contrasts(r):
    a,b,c,d=[r[k] for k in ('real','none','lag_real','lag_none')]
    u,v,w,z=[r[k] for k in ('random_real','random_none','random_lag_real','random_lag_none')]
    return dict(orig_gap=a-b, lag_gap=c-d, tokens_gain=d-b, real_change=c-a,
                gap_reduction=(a-b)-(c-d), random_orig_gap=u-v, random_lag_gap=w-z,
                excess_orig=(a-b)-(u-v),excess_lag=(c-d)-(w-z))

def summary(rows):
    if not rows:
        raise ValueError('No paired errors')
    groups=defaultdict(list)
    for r in rows:
        groups[r['prompt']].append(contrasts(r))
    print('Errors',len(rows),'prompts',len(groups),'suffix matches, excludes supplied token and bonus')
    for prefix in ('','random_'):
        print(prefix or 'error', {k:round(sum(r[prefix+k] for r in rows)/len(rows),4)
                                for k in ('real','none','lag_real','lag_none')})
    for key in contrasts(rows[0]):
        aggregates=[(sum(r[key] for r in g),len(g)) for g in groups.values()]
        rng=random.Random(128)
        def mean(sample):
            return sum(a for a,n in sample)/sum(n for a,n in sample)
        bs=sorted(mean(rng.choices(aggregates,k=len(groups))) for _ in range(3000))
        print(f'{key}: {mean(aggregates):.4f}  paired prompt 95% CI [{bs[75]:.4f}, {bs[2924]:.4f}]')

def main():
    p=argparse.ArgumentParser()
    for k in ('source','cache','lag','out'):
        p.add_argument('--'+k,required=True)
    args=p.parse_args()
    import torch
    from exp107_lift_diag import load_seqs
    from exp27_refresh import blocks_logits,matched
    from dflash.model import extract_context_feature
    from hspec.models import load_draft,load_target
    src=Path(args.source).read_bytes()
    base=json.loads(src)
    original='z-lab/Qwen3-8B-DFlash-b16'
    if base['config']['draft']!=original or not base['config'].get('cache') or not base.get('audit'):
        raise ValueError('Use audited exp127 cache orig.json')
    args.max_len=1024
    seqs=load_seqs(args)[:48]
    groups=defaultdict(list)
    for r in base['rows']:
        groups[r['seq']].append(r)
    print('Exploratory only. Training overlap unknown. Replaying',len(base['rows']),'audited anchors.')
    target=load_target('Qwen/Qwen3-8B','cuda')
    orig,lag=[load_draft(m,'cuda') for m in (original,args.lag)]
    if not (orig.block_size==lag.block_size==16 and list(orig.target_layer_ids)==list(lag.target_layer_ids)):
        raise ValueError('Expected matching b16 taps')
    rows=[]
    with torch.inference_mode():
        for i,rs in groups.items():
            ids,n=seqs[i]
            x=ids.cuda()
            y=ids.tolist()
            prompt=hashlib.sha256(str(y[:n]).encode()).hexdigest()
            if any(r['prompt']!=prompt for r in rs):
                raise ValueError('Cache prompt order changed')
            hs=target(x[None],output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
            feats=extract_context_feature(hs,list(orig.target_layer_ids))
            del hs
            def predict(model,a,g):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    return blocks_logits(model,target,feats[:,:a-g],x[:a+1],[(a,g)],16)[0].argmax(-1).tolist()
            def suffix(model,a,g):
                return matched(predict(model,a,g),y[a+1:a+16])
            for r,t,g in pairs(rs):
                a=r['s']+g
                if suffix(orig,r['s'],0)!=g-1:
                    raise ValueError(f"Original cut changed at {i}/{r['s']}")
                row=dict(r,control_start=t,lag=g)
                for prefix,j in [('',a),('random_',t+g)]:
                    for m,model in [('',orig),('lag_',lag)]:
                        for k,length in [('real',0),('none',g)]:
                            name=prefix+m+k
                            val=suffix(model,j,length)
                            if name in r and r[name]!=val:
                                raise ValueError(f"Replay mismatch at {i}/{j}/{name}")
                            row[name]=val
                rows.append(row)
            del feats
            print('Sequence',i,'cumulative errors',len(rows),flush=True)
    Path(args.out).write_text(json.dumps(dict(config=vars(args),source_sha256=hashlib.sha256(src).hexdigest(),
        training_overlap='unknown',rows=rows)))
    summary(rows)

if __name__=='__main__':
    main()
