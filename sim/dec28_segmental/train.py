"""Fit fixed and latent action partitions with matched causal encoders and motor heads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from model import CHUNKS,CONTEXT,MAX,TICKS,Segmental,online_starts


class Bank:
    def __init__(self,root,rows):
        self.rows=rows;x=[];q=[];a=[];starts=[];sizes=[];left=0
        for row in rows:
            with np.load(root/'episodes'/row['file']) as f:
                z=f['raw'];ctrl=f['a']
                if len(z)<CONTEXT+TICKS+1:raise ValueError(row['file'])
                x.append(z);q.append(f['q']);a.append(ctrl);starts.append(left);sizes.append(len(z));left+=len(z)
        self.x=np.concatenate(x);self.q=np.concatenate(q);self.a=np.concatenate(a)
        self.task=np.array([r['task'] for r in rows]);self.start=np.array(starts);self.size=np.array(sizes)

    def read(self,ids,offset,stats,text,device='cuda'):
        t=self.start[ids,None]+offset[:,None]+np.arange(CONTEXT+TICKS)
        def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
        x=tensor(self.x[t]);q=(tensor(self.q[t])-stats['qm'])/stats['qs']
        pa=self.a[np.maximum(self.start[ids,None],t-1)].copy()
        pa[t==self.start[ids,None]]=0
        prev=(tensor(pa)-stats['am'])/stats['as']
        target=(tensor(self.a[t[:,CONTEXT:]])-stats['am'])/stats['as']
        return x,q,prev,text[self.task[ids]],target


def source_stats(bank):
    def t(x):return torch.tensor(x,device='cuda',dtype=torch.float32)
    return {'am':t(bank.a.mean(0)),'as':t(bank.a.std(0)).clamp_min(.01),'qm':t(bank.q.mean(0)),'qs':t(bank.q.std(0)).clamp_min(.003)}


def freeze(path,payload):
    v=json.dumps(payload,indent=2,allow_nan=False)
    if path.exists() and path.read_text()!=v:raise ValueError('Registered specification changed')
    path.write_text(v)


def objective(model,motor,hazard,target,kind,temp):
    cost=model.costs(motor,target)
    if kind=='fixed':
        index=torch.all(model.lengths==7,dim=1).nonzero().flatten()
        return cost[:,index].mean()
    return (-temp*torch.logsumexp(model.log_prior(hazard)-cost/temp,dim=1)).mean()


@torch.no_grad()
def evaluate(model,bank,stats,text,kind):
    model.eval()
    rng=np.random.default_rng(957);rows=[];zstat=[]
    for i in range(0,len(bank.rows),24):
        ids=np.arange(i,min(i+24,len(bank.rows)))
        offsets=np.array([rng.integers(n-CONTEXT-TICKS+1) for n in bank.size[ids]])
        x,q,prev,lang,truth=bank.read(ids,offsets,stats,text)
        motor,hazard,z=model.outputs(x,q,prev,lang,kind)
        oracle=model.costs(motor,truth).argmin(1)
        source=motor.detach().cpu().numpy();a=truth.detach().cpu().numpy();g=hazard.sigmoid().cpu().numpy()
        for j,ix in enumerate(ids):
            cuts={'native':online_starts(g[j],kind),'fixed':[0,8,16,24],'shuffled':online_starts(rng.permutation(g[j]),kind),
                  'oracle':model.starts[oracle[j]].cpu().tolist()}
            metrics={}
            for name,start in cuts.items():
                commands=np.concatenate([source[j,s,:e-s] for s,e in zip(start,start[1:]+[TICKS])])
                metrics[name]=float(np.abs(commands-a[j]).mean())
            rows.append(dict(episode=bank.rows[ix]['id'],task=bank.rows[ix]['task'],offset=int(offsets[j]),cuts=cuts['native'],prob=g[j].tolist(),mae=metrics))
        zstat.append(z[:,CONTEXT::4].flatten(0,1).cpu())
    s=torch.linalg.eigvalsh(torch.cov(torch.cat(zstat).T)).clamp_min(0)
    model.train()
    return dict(rows=rows,rank=float(s.sum().square()/s.square().sum()),macro={k:float(np.mean([np.mean([r['mae'][k] for r in rows if r['task']==task]) for task in set(bank.task)])) for k in rows[0]['mae']})


def run(base,out,weights,code,text_path,steps,seeds):
    sys.path.insert(0,str(code));from straight_model import VisualEncoder
    design=json.loads((base/'design.json').read_text())['splits']
    out.mkdir(exist_ok=True,parents=True)
    protocol=dict(steps=steps,seeds=seeds,window=32,context=4,segments=4,min=4,max=12,paths=489,temperature=.025,
        task='Given causal image, language, robot state and previous commands, issue seven-axis command sequences. Fit DINO-based guarded temporally straightened encoder, mixer and motor jointly using the exact marginal imitation objective over valid causal ways to replan.',
        priors=['fixed8','causal direct','causal signed'],online='At each admissible tick evaluate hazard using current and past observations. Stop when elapsed admissible cumulative hazard reaches 50%; force last feasible tick. Every 32-tick block has four starts.',
        tests='One independently fixed 32-tick window per demonstration. Compare native, same-weights fixed8, permuted within-window hazard, and a hindsight oracle with future command truth. Oracle unavailable to policy. Macro means over tasks.',
        source_sha=sha256((base/'design.json').read_bytes()).hexdigest(),initial_weights=sha256(weights.read_bytes()).hexdigest(),
        control='All initialization, batch indices, optimizer, step count and motor/encoder shapes matched within model seed.',
        files={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('model.py'))})
    freeze(out/'protocol.json',protocol)
    train=Bank(base,design['train']);valid=Bank(base,design['validation']);test=Bank(base,design['unseen']);stats=source_stats(train)
    with np.load(text_path) as f:
        words=torch.as_tensor(f['tokens'],dtype=torch.float32,device='cuda');mask=torch.as_tensor(f['mask'],device='cuda').bool()
        text=(words*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True).clamp_min(1)
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    for seed in seeds:
        for kind in ('fixed','direct','signed'):
            label=f'{kind}_{seed}';receipt=out/(label+'.json')
            if receipt.exists():continue
            torch.manual_seed(seed);rng=np.random.default_rng(seed+918);enc=VisualEncoder(ck['large']);enc.load_state_dict(ck['encoder'])
            model=Segmental(enc,words.shape[-1]).cuda()
            opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':3.e-5},{'params':[p for n,p in model.named_parameters() if not n.startswith('encoder.')],'lr':3.e-4}],weight_decay=.005)
            grads=[];tic=time.monotonic();losses=[]
            for step in range(1,steps+1):
                ids=rng.integers(len(train.rows),size=48);offset=(rng.random(len(ids))*(train.size[ids]-CONTEXT-TICKS+1)).astype(int)
                x,q,prev,lang,target=train.read(ids,offset,stats,text)
                motor,g,z=model.outputs(x,q,prev,lang,kind)
                loss=objective(model,motor,g,target,kind,.025)
                if not torch.isfinite(loss):raise ValueError(f'Nonfinite training {label} {step}')
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                if step in (1,100,1000,steps):
                    grads.append([step,0. if model.plane.weight.grad is None else float(model.plane.weight.grad.norm()),float(next(model.encoder.parameters()).grad.norm())])
                if step%500==0:
                    losses.append([step,float(loss.detach())]);print(label,step,round(time.monotonic()-tic,1),float(loss.detach()),flush=True)
            results={k:evaluate(model,b,stats,text,kind) for k,b in [('validation',valid),('test',test)]}
            dest=out/(label+'.pt');tmp=dest.with_suffix('.part');torch.save(dict(weights=model.state_dict(),stats=stats,kind=kind,seed=seed,lang_dim=words.shape[-1]),tmp);tmp.replace(dest)
            record=dict(seed=seed,kind=kind,seconds=time.monotonic()-tic,loss=losses,gradients=grads,weights=sha256(dest.read_bytes()).hexdigest(),**results)
            tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(record,allow_nan=False));tmp.replace(receipt)
            print(label,results['test']['macro'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','out','weights','code','text'):p.add_argument(name,type=Path)
    p.add_argument('--steps',type=int,default=6000);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    run(a.base,a.out,a.weights,a.code,a.text,a.steps,a.seeds)
