"""Matched lag training and greedy prefix replay on fresh Qwen3 responses."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp129_loop import starts, measure, LAGS, STEPS, ROUNDS

TARGET = 'Qwen/Qwen3-8B'
DRAFT = 'z-lab/Qwen3-8B-DFlash-b16'
SEED = 130
BINS = [(0, 0), (1, 8), (9, 16), (17, 32), (33, 64), (65, 96)]
WEIGHTS = [30, 20, 15, 15, 10, 10]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(path, counts):
    from datasets import load_dataset
    from hspec.data import format_prompt
    from hspec.models import load_tokenizer
    tok = load_tokenizer(TARGET)
    seen = set()
    prompts = {}
    for split, count in zip(('test', 'train'), counts):
        ds = load_dataset('openai/gsm8k', 'main', split=split)
        pool = list(ds['question'])
        random.Random(SEED).shuffle(pool)
        prompts[split] = []
        for q in pool:
            ids = tok.encode(format_prompt(tok, q), add_special_tokens=False)
            key = ' '.join(q.casefold().split())
            if key in seen or tuple(ids) in seen or len(ids) > 512:
                continue
            seen.update((key, tuple(ids)))
            prompts[split].append(ids)
            if len(prompts[split]) == count:
                break
        if len(prompts[split]) != count:
            raise ValueError('Insufficient unique prompts')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(prompts, f)
    print('Prepared test/train:', counts, digest(prompts))


def plan(n, length, seed):
    # Draw once for both arms. Never remove prompt features. Remap only
    # long-lag examples in the control, preserving zero-lag examples exactly.
    rng = random.Random(seed)
    last = length-16
    eligible = [j for j, (_, hi) in enumerate(BINS) if n+hi <= last]
    if not eligible:
        raise ValueError('Short response')
    blocks = []
    for j in rng.choices(eligible, weights=WEIGHTS[:len(eligible)], k=16):
        g = rng.randint(*BINS[j])
        a = rng.randint(n+g, last)
        blocks.append((a, g if g <= 16 else rng.randint(1, 16), g))
    return blocks


def generate(run):
    import torch
    from hspec.models import load_target, load_tokenizer
    prompts = json.loads((run/'prompts.json').read_text())
    tok = load_tokenizer(TARGET)
    model = load_target(TARGET)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.inference_mode():
        for split, pool in prompts.items():
            for j in range(0, len(pool), 16):
                dest = run/f'{split}_{j:05}.json'
                if dest.exists():
                    continue
                batch = pool[j:j+16]
                width = max(map(len, batch))
                x = torch.tensor([[pad]*(width-len(p))+p for p in batch], device='cuda')
                mask = torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in batch], device='cuda')
                out = model.generate(input_ids=x, attention_mask=mask, do_sample=False,
                                     max_new_tokens=384, pad_token_id=pad)
                rows = []
                for p, tail in zip(batch, out[:, width:].tolist()):
                    end = next((i+1 for i,t in enumerate(tail) if t in stops), len(tail))
                    rows.append(p+tail[:end])
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows))
                tmp.replace(dest)
                print('Generated', split, j+len(batch), '/', len(pool))


def read_split(run, split):
    prompts = json.loads((run/'prompts.json').read_text())
    train = {tuple(p) for p in prompts['train']}
    if any(tuple(p) in train for p in prompts['test']):
        raise ValueError('Prompt overlap')
    pool = prompts[split]
    rows = []
    for j in range(0, len(pool), 16):
        batch = json.loads((run/f'{split}_{j:05}.json').read_text())
        for p, ids in zip(pool[j:j+16], batch, strict=True):
            if ids[:len(p)] != p:
                raise ValueError('Stale data')
            if len(ids)-len(p) >= 16:
                rows.append((len(p), ids))
    if not rows:
        raise ValueError('No eligible responses')
    return rows


def train(run, arm):
    import torch
    from dflash.model import extract_context_feature
    from hspec.models import load_target, load_draft
    from hspec.lagtrain import block_loss
    data = read_split(run, 'train')
    torch.manual_seed(SEED)
    target = load_target(TARGET).requires_grad_(False)
    draft = load_draft(DRAFT).float().train()
    if draft.block_size != 16:
        raise ValueError('Expected b16')
    opt = torch.optim.AdamW(draft.parameters(), lr=3e-5, betas=(0.9,0.95),
                            weight_decay=0., foreach=False)
    order = list(range(len(data)))
    random.Random(SEED).shuffle(order)
    total = math.ceil(len(order)/4)
    hist = Counter()
    schedule = hashlib.sha256()
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(total):
        batch = order[step*4:step*4+4]
        lr = 3e-5 * min(1., (step+1)/min(50,max(1,total//10))) * (1+math.cos(math.pi*step/total))/2
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        for i in batch:
            n, raw = data[i]
            pairs = plan(n,len(raw),SEED+i)
            schedule.update(digest((i,pairs)).encode())
            blocks = [(a, short if arm==16 else long) for a,short,long in pairs]
            hist.update(g for a,g in blocks)
            ids = torch.tensor(raw,device='cuda')
            with torch.no_grad():
                hs = target(ids[None], output_hidden_states=True, use_cache=False,
                            logits_to_keep=1).hidden_states
                feats = extract_context_feature(hs,draft.target_layer_ids)
                del hs
            for j in range(0,16,4):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss,_ = block_loss(draft,target,feats,ids,blocks[j:j+4],16,0.9)
                scaled = loss/(4*len(batch))
                scaled.backward()
                loss_sum += float(scaled.detach())
        torch.nn.utils.clip_grad_norm_(draft.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%20==0 or step+1==total:
            print(arm,step+1,'/',total,'loss',round(loss_sum,4),'elapsed',round(time.monotonic()-start))
    torch.cuda.synchronize()
    stats = dict(arm=arm,seconds=time.monotonic()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                 train_hash=digest(data),schedule=schedule.hexdigest(),steps=total,blocks=sum(hist.values()),
                 lag_counts=dict(hist),input_rows=sum((16+g)*v for g,v in hist.items()))
    print(stats)
    del opt
    draft.zero_grad(set_to_none=True)
    draft.bfloat16().eval().save_pretrained(run/f'lag{arm}')
    (run/f'train{arm}.json').write_text(json.dumps(stats))


def terminal(s, score, k):
    # At budget j+1 use all 15 predictions of the final call. Earlier
    # calls contribute k tokens each. Once a kept prefix fails, stop scoring.
    totals = []
    for j in range(ROUNDS):
        m = score('lag' if j else 'orig',s+j*k,j*k)
        totals.append(j*k+m)
        if m < k:
            totals.extend([totals[-1]]*(ROUNDS-j-1))
            break
    return totals


def evaluate(run, per_seq):
    import torch
    from exp27_refresh import blocks_logits, matched
    from dflash.model import extract_context_feature
    from hspec.models import load_target, load_draft
    stats = [json.loads((run/f'train{a}.json').read_text()) for a in (16,96)]
    if any(stats[0][key]!=stats[1][key] for key in ('schedule','train_hash','steps','blocks')):
        raise ValueError('Training arms differ in data or schedule')
    data = read_split(run,'test')
    target = load_target(TARGET)
    models = {k:load_draft(v) for k,v in [('orig',DRAFT),('16',str(run/'lag16')),('96',str(run/'lag96'))]}
    lids = list(models['orig'].target_layer_ids)
    if any(m.block_size!=16 or list(m.target_layer_ids)!=lids for m in models.values()):
        raise ValueError('Mismatched taps')
    audit = Counter()
    rows = []
    with torch.inference_mode():
        for i,(lo,y) in enumerate(data):
            if len(y)-lo<136:
                audit['short']+=1
                continue
            x = torch.tensor(y,device='cuda')
            hs = target(x[None], output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
            feats = extract_context_feature(hs,lids)
            greedy = []
            for j in range(lo,len(y)-1,64):
                greedy.extend(target.lm_head(hs[-1][0,j:min(j+64,len(y)-1)]).argmax(-1).tolist())
            del hs
            bad = [u!=v for u,v in zip(greedy,y[lo+1:],strict=True)]
            pool = starts(lo,[False]*lo+bad)
            audit.update(mismatches=sum(bad),checked=len(bad),valid=len(pool),possible=len(y)-max(18,lo)-135)
            @lru_cache(None)
            def score(key,a,g):
                assert a-g>=lo and a+15<len(y)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits = blocks_logits(models[key],target,feats[:,:a-g],x[:a+1],[(a,g)],16)
                return matched(logits[0].argmax(-1).tolist(),y[a+1:a+16])
            for s in random.Random(130+i).sample(pool,min(per_seq,len(pool))):
                row = dict(prompt=digest(y[:lo]),s=s)
                for arm in ('16','96'):
                    def predict(key,a,g):
                        return score(arm if key=='lag' else key,a,g)
                    result = measure(s,predict)
                    result['terminal'] = {str(k):terminal(s,predict,k) for k in STEPS}
                    row[arm] = result
                rows.append(row)
            score.cache_clear()
            print('Test',i+1,'windows',len(rows))
    print('Audit',audit)
    if not rows:
        raise ValueError('No valid windows')
    report = dict(train=stats,audit=audit,lags=LAGS,test_hash=digest(data),rows=rows)
    (run/'paired.json').write_text(json.dumps(report))
    summarize(rows)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['prompt']].append(r)
    print('Paired windows',len(rows),'prompts',len(groups),'common first',mean(r['16']['first'] for r in rows))
    def compare(label, metric):
        pairs = [(sum(metric(r['16']) for r in rs),sum(metric(r['96']) for r in rs),len(rs))
                 for rs in groups.values()]
        a,b = [sum(t[j] for t in pairs)/len(rows) for j in (0,1)]
        rng = random.Random(SEED)
        bs = []
        for _ in range(2000):
            sample = rng.choices(pairs,k=len(pairs))
            bs.append(sum(v-u for u,v,n in sample)/sum(n for _,_,n in sample))
        bs.sort()
        print(f'{label} 16={a:.3f} 96={b:.3f} delta={b-a:.3f} prompt CI [{bs[50]:.3f},{bs[1949]:.3f}]')
    for j,g in enumerate(LAGS):
        compare(f'lag {g}',lambda r:r['sweep']['lag'][j])
    for arm in ('16','96'):
        print('Oracle matches',arm,[round(mean(r[arm]['loops']['lag'][j]['matches'] for r in rows),3)
                                    for j in range(ROUNDS)])
    for k in STEPS:
        for j in (2,4,8):
            compare(f'stride {k} calls {j}',lambda r:r['terminal'][str(k)][j-1])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','generate','16','96','eval'])
    p.add_argument('run',type=Path)
    p.add_argument('--train',type=int,default=1536)
    p.add_argument('--test',type=int,default=96)
    p.add_argument('--per-seq',type=int,default=4)
    a=p.parse_args()
    if a.stage=='prepare':
        prepare(a.run/'prompts.json',(a.test,a.train))
    elif a.stage=='generate':
        generate(a.run)
    elif a.stage=='eval':
        evaluate(a.run,a.per_seq)
    else:
        train(a.run,int(a.stage))
