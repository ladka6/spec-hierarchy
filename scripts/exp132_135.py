"""Frozen diagnostics. No fitting, optimization or threshold selection."""
from collections import defaultdict
from functools import lru_cache
import argparse
import json
from pathlib import Path
import random
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exp130 import TARGET,DRAFT,read_split,digest,starts
from exp131 import oracle

K = (1,2,4,8,16,32)


def match(pred,truth):
    return next((i for i,(a,b) in enumerate(zip(pred,truth)) if a!=b),len(pred))


def cuts(p,margin,entropy,ids):
    # Failure hazard from the drafter's own normalized max probability.
    survive=1.
    mass=[]
    for q in p:
        mass.append(survive*(1-q))
        survive*=q
    mass.append(survive)
    return dict(conf=next((i for i,q in enumerate(p) if q<.5),15),
                hazard=mass.index(max(mass)),
                margin=next((i for i,q in enumerate(margin) if q<.2),15),
                entropy=next((i for i,q in enumerate(entropy) if q>1.),15),
                repeat=next((i for i in range(1,15) if ids[i]==ids[i-1]),15))


def replay(fetch,truth,rule,threshold,n=8):
    # Only access a cached correct prefix after all retained tokens match.
    pos=0
    bans=()
    scores=[]
    decisions=[]
    for j in range(n):
        info=fetch(j==0,pos,bans)
        e=match(info['ids'],truth[pos:pos+15])
        scores.append(pos+e)
        if j==n-1:
            break
        c=info['cuts'][rule]
        reject=c<15 and info['p'][c]<threshold
        if not reject and c==0:
            c=1
        decisions.append([pos,c,e,reject])
        if c>e:
            scores.extend([pos+e]*(n-len(scores)))
            break
        bans=((bans if c==0 else ())+ (info['ids'][c],)) if reject else ()
        pos+=c
    return dict(matches=scores,decisions=decisions)


def variants(tail,other,seed):
    shuffled=list(tail)
    random.Random(seed).shuffle(shuffled)
    return dict(empty=[],ordered=tail,shuffled=shuffled,other=other[:len(tail)],
                first=tail[:1],later=[None]+tail[1:] if tail else [])


def rank(ids,t):
    return ids.index(t)+1 if t in ids else 33


def compare(rows,fn):
    by=defaultdict(list)
    for r in rows:
        by[r['prompt']].append(fn(r))
    if not by:
        return 'NA'
    pairs=[(sum(v),len(v)) for v in by.values()]
    def avg(a):
        return sum(x for x,n in a)/sum(n for x,n in a)
    rng=random.Random(132)
    boot=sorted(avg(rng.choices(pairs,k=len(pairs))) for _ in range(2000))
    return f'{avg(pairs):.3f} [{boot[50]:.3f},{boot[1949]:.3f}]'


def summarize(rows):
    print('Windows',len(rows),'prompts',len({r['prompt'] for r in rows}),
          'first',round(mean(r['e'] for r in rows),3))
    def avg(rs,fn):
        return round(mean(fn(r) for r in rs),4) if rs else None
    print('132 first block: rule early exact late; precision among flagged; coverage of errors')
    for rule in rows[0]['cuts']:
        flags=[r for r in rows if r['cuts'][rule]<15]
        hits=sum(r['cuts'][rule]==r['e'] for r in flags)
        print(rule,*[avg(rows,lambda r:f(r['cuts'][rule]-r['e'])) for f in
                      (lambda x:x<0,lambda x:x==0,lambda x:x>0)],
              round(hits/max(1,len(flags)),3),round(hits/max(1,sum(r['e']<15 for r in rows)),3))
    err=[r for r in rows if r['e']<15]
    for arm in ('16','96'):
        print('Arm',arm,'132 no oracle. Matches at 2,4,8 calls and four-call gain over one, prompt CI')
        for key in rows[0][arm]['policy']:
            def score(r,j):
                return r[arm]['policy'][key]['matches'][j-1]
            print(key,[avg(rows,lambda r:score(r,j)) for j in (2,4,8)],
                  compare(rows,lambda r:score(r,4)-r['e']))
        for g in ('0','8','16','32','64','96'):
            probes=[r[arm]['probes'][g] for r in rows]
            print('132 lag',g,'exact/late', {key:(avg(probes,lambda p:p['cuts'][key]==p['e']),
                avg(probes,lambda p:p['cuts'][key]>p['e'])) for key in probes[0]['cuts']})
        for threshold in (.8,.9,.95,.99):
            flags=[r for r in rows if min(r['p'])<1-threshold]
            print('132 nominal rejection',threshold,'flagged',len(flags),'exact among flagged',
                  avg(flags,lambda r:next(i for i,q in enumerate(r['p']) if q<1-threshold)==r['e']))
        tail=[r for r in err if r['e']<=12]
        print('133 oracle boundary, suffix length >=2, n',len(tail),'masked top-1')
        for key in ('empty','ordered','shuffled','other','first','later'):
            print(key,avg(tail,lambda r:r[arm]['suffix'][key]==1))
        for ref in ('empty','shuffled','other'):
            print('ordered minus',ref,compare(tail,lambda r:
                int(r[arm]['suffix']['ordered']==1)-int(r[arm]['suffix'][ref]==1)))
        print('134 oracle error, n',len(err),'coverage at',K,'excluding known wrong token')
        for key in ('original','restart','product','fresh'):
            print(key,[avg(err,lambda r:r[arm]['rank'][key]<=k) for k in K])
        print('135 feedback conditions, matched prefix at two calls, including clean windows')
        for key in rows[0][arm]['feedback']:
            print(key,avg(rows,lambda r:r[arm]['feedback'][key]))
        for key in ('exact','reject'):
            print('135',key,'at 2,4,8 calls',
                  [avg(rows,lambda r:r[arm][key][j-1]) for j in (2,4,8)])


def run(root,out):
    import torch
    from exp27_refresh import blocks_logits
    from dflash.model import extract_context_feature
    from hspec.models import load_target,load_draft
    src=json.loads((root/'paired.json').read_text())
    data=read_split(root,'test')
    if digest(data)!=src['test_hash']:
        raise ValueError('Test hash changed')
    selected=defaultdict(list)
    for r in src['rows']:
        selected[r['prompt']].append(r)
    target=load_target(TARGET)
    models={k:load_draft(v) for k,v in [('orig',DRAFT),('16',str(root/'lag16')),('96',str(root/'lag96'))]}
    lids=list(models['orig'].target_layer_ids)
    if any(m.block_size!=16 or list(m.target_layer_ids)!=lids for m in models.values()):
        raise ValueError('Unexpected model configuration')
    rows=[]
    donors={}
    with torch.inference_mode():
        # Obtain unrelated predicted tokens from a distinct prompt, never gold suffixes.
        eligible=[(lo,y) for lo,y in data if digest(y[:lo]) in selected]
        if len(eligible)<2:
            raise ValueError('Need distinct donor prompts')
        for lo,y in eligible+[eligible[0]]:
            prompt=digest(y[:lo])
            if prompt not in selected:
                continue
            x=torch.tensor(y,device='cuda')
            hs=target(x[None],output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
            feats=extract_context_feature(hs,lids)
            greedy=[]
            for j in range(lo,len(y)-1,64):
                greedy.extend(target.lm_head(hs[-1][0,j:min(j+64,len(y)-1)]).argmax(-1).tolist())
            final=hs[-1]
            del hs
            valid=set(starts(lo,[False]*lo+[a!=b for a,b in zip(greedy,y[lo+1:],strict=True)]))

            def logits(model,a,end,tail=()):
                assert lo<=end<=a and a+15<len(y)
                # Offset 1 (the error) remains masked. Reveal only proposed suffix tokens.
                future=[0]+[0 if t is None else t for t in tail]
                tokens=torch.cat((x[:a+1],x.new_tensor(future)))
                reveal=tuple(j+2 for j,t in enumerate(tail) if t is not None)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    return blocks_logits(models[model],target,feats[:,:end],tokens,
                                         [(a,a-end,reveal)],16)[0].float()

            if not donors:
                s=selected[prompt][0]['s']
                donors[prompt]=logits('orig',s,s).argmax(-1).tolist()
                del feats,final
                continue
            donor=next(v for k,v in donors.items() if k!=prompt)
            for old in selected[prompt]:
                s=old['s']
                if s not in valid:
                    raise ValueError('Greedy window changed')
                y0=y[s+1:]
                initial=logits('orig',s,s)
                ids=initial.argmax(-1).tolist()
                donors.setdefault(prompt,ids)
                e=match(ids,y0)
                if e!=old['16']['first']:
                    raise ValueError('First block mismatch')
                row=dict(prompt=prompt,s=s,e=e)
                for arm in ('16','96'):
                    @lru_cache(None)
                    def fetch(first,pos,bans):
                        z=initial.clone() if first else logits(arm,s+pos,s)
                        if bans:
                            z[0,list(bans)]=-torch.inf
                        pred=z.argmax(-1).tolist()
                        prob=z.softmax(-1)
                        top=prob.topk(2).values
                        p=top[:,0].tolist()
                        margin=(top[:,0]-top[:,1]).tolist()
                        entropy=(-(prob*prob.clamp_min(1e-30).log()).sum(-1)).tolist()
                        return dict(ids=pred,p=p,cuts=cuts(p,margin,entropy,pred))
                    base=fetch(True,0,())
                    row.update(p=base['p'],cuts=base['cuts'])
                    d=row[arm]={}
                    d['probes']={}
                    for g in (0,8,16,32,64,96):
                        z=logits(arm,s+96,s+96-g)
                        pred=z.argmax(-1).tolist()
                        prob=z.softmax(-1)
                        top=prob.topk(2).values
                        ent=(-(prob*prob.clamp_min(1e-30).log()).sum(-1)).tolist()
                        d['probes'][str(g)]=dict(e=match(pred,y[s+97:]),cuts=cuts(
                            top[:,0].tolist(),(top[:,0]-top[:,1]).tolist(),ent,pred))
                    d['policy']={f'{rule}_{threshold}':replay(fetch,y0,rule,threshold)
                                 for rule in ('conf','hazard','margin','entropy','repeat')
                                 for threshold in (0.,.1,.5)}
                    def probe(first,pos,bans):
                        pred=fetch(first,pos,bans)['ids']
                        m=match(pred,y0[pos:])
                        return m,pred[m] if m<15 else None,0
                    for mask,key in [(False,'exact'),(True,'reject')]:
                        d[key]=oracle(probe,False,mask)['matches']
                    a=s+e
                    frozen=logits(arm,a,s)
                    fresh=logits(arm,a,a)
                    feedback=d['feedback']={}
                    def length(z):
                        return e+match(z.argmax(-1).tolist(),y0[e:])
                    feedback['cut']=length(frozen)
                    feedback['cut_fresh']=length(fresh)
                    feedback['error_bit']=e if e<15 else feedback['cut']
                    if e==15:
                        for k in ('reject','rank4','rank16','target_prob','correct','fresh_reject','fresh_correct','cap4_reject','cap1_reject','reanchor','fresh_reanchor'):
                            feedback[k]=feedback['cut_fresh' if k.startswith('fresh') else 'cut']
                    else:
                        t,w=y0[e],ids[e]
                        def candidates(z):
                            z=z.clone()
                            z[w]=-torch.inf
                            return z.topk(32).indices.tolist()
                        d['rank']={name:rank(candidates(z),t) for name,z in
                                   [('original',initial[e]),('restart',frozen[0]),
                                    ('product',initial[e]+frozen[0]),('fresh',fresh[0])]}
                        tail=ids[e+1:]
                        d['suffix']={k:rank(candidates(logits(arm,a,s,v)[0]),t) if v else d['rank']['restart']
                                     for k,v in variants(tail,donor,s+132).items()}
                        frozen[0,w]=-torch.inf
                        fresh[0,w]=-torch.inf
                        feedback['reject']=length(frozen)
                        feedback['fresh_reject']=length(fresh)
                        for g in (1,4):
                            partial=logits(arm,a,max(s,a-g))
                            partial[0,w]=-torch.inf
                            feedback[f'cap{g}_reject']=length(partial)
                        for key,end in [('reanchor',s),('fresh_reanchor',a+1)]:
                            feedback[key]=e+1+match(logits(arm,a+1,end).argmax(-1).tolist(),y0[e+1:])
                        # Shared-tail oracle changes only the boundary token.
                        gain=e+1+match(frozen[1:].argmax(-1).tolist(),y0[e+1:])
                        for k in (4,16):
                            feedback[f'rank{k}']=gain if d['rank']['restart']<=k else e
                        feedback['correct']=gain
                        feedback['fresh_correct']=e+1+match(fresh[1:].argmax(-1).tolist(),y0[e+1:])
                        # Exact target probability of rejected token, no identity of winner.
                        # Substitute the observed probability and renormalize alternatives.
                        pt=target.lm_head(final[0,a]).float().softmax(-1)[w].item()
                        feedback['target_prob']=feedback['reject'] if pt<(1-pt)*frozen[0].softmax(-1).max().item() else e
                    if feedback['reject']!=d['reject'][1] or feedback['cut']!=d['exact'][1]:
                        raise ValueError('Oracle replay mismatch')
                    fetch.cache_clear()
                rows.append(row)
            del feats,final
            print('Scored',len(rows),'/',len(src['rows']),flush=True)
    if not rows or len(rows)!=len(src['rows']):
        raise ValueError('Missing windows or fewer than two prompts')
    out.write_text(json.dumps(dict(source_hash=digest(src),rows=rows)))
    summarize(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
