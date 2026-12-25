"""Compare one draw, expected replacement utility, and equal-query source breadth."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from donor_fit import Head,calibrate,choice,probabilities
from donor_collect import digest,actual_cost


def inputs(root,rows,device):
    data=[]
    for row in rows:
        p=root/'windows'/(row['name']+'.npz')
        if digest(p)!=row['sha256']:raise ValueError(p)
        with np.load(p) as w:data.append([w[k] for k in ('z','q','prev')])
    return tuple(torch.tensor(np.stack(col),device=device,dtype=torch.float32) for col in zip(*data))


def costs(root,rows,scale,kind):
    data=[]
    for r in rows:
        key=r['name']
        with np.load(root/'windows'/(key+'.npz')) as w:truth=w['action']
        original=None
        if kind=='test':
            files=[root/'test_draws'/f'{key}_{idx}.npz' for idx in [1,2]]
        else:
            orig=root/'original'/(key+'.npz');assert digest(orig)==r['original_sha']
            with np.load(orig) as f:original=f['plans'][0].copy()
            files=[orig]
            if kind=='expected':files+=[root/'train_draws'/f'{key}_{idx}.npz' for idx in [1,2]]
        out=[]
        for p in files:
            with np.load(p) as f:
                plans=f['plans'];v=actual_cost(plans,truth,scale)
                if original is not None and not np.array_equal(plans[0],original):raise ValueError('Initial source plan changed')
                np.testing.assert_allclose(v,f['cost'],atol=5.e-7,rtol=1.e-5);out.append(v)
        data.append(np.stack(out))
    return np.stack(data)


def train(root):
    spec=json.loads((root/'registration.json').read_text());assert digest(root/'code/fit.py')==spec['source_hash']['fit.py']
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    scale=np.maximum(spec['source_action_std'],.001)
    val=(*inputs(root,spec['validation'],dev),torch.tensor(costs(root,spec['validation'],scale,'single')[:,0],device=dev,dtype=torch.float32))
    test=inputs(root,spec['test'],dev)
    basecost=costs(root,spec['train'],scale,'single')[:,0];normal=max(.003,float(np.median(basecost.max(1)-basecost.min(1))))
    heads=root/'heads';heads.mkdir(exist_ok=True);receipt={};decisions={};prefix_check={}
    for kind in ('single','expected','breadth'):
        rows=spec['train']+ (spec['breadth'] if kind=='breadth' else [])
        z,q,prev=inputs(root,rows,dev);arr=costs(root,rows,scale,kind).mean(1)
        target=torch.tensor((arr-arr.min(1,keepdims=True))/normal,device=dev,dtype=torch.float32)
        for mode in ('geometry','free'):
            ensemble=[]
            for seed in spec['seeds']:
                torch.manual_seed(seed);model=Head(mode).to(dev);x=model.features(z,q,prev)
                model.mean.copy_(x.mean((0,1)));model.std.copy_(x.std((0,1)).clamp_min(.002))
                optim=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.003);best=None
                path=heads/f'{kind}_{mode}_{seed}.pt'
                for step in range(1,301):
                    idx=torch.randint(len(z),(48,),device=dev)
                    prob=probabilities(model.logits(z[idx],q[idx],prev[idx]))
                    teacher=(-target[idx]/.45).softmax(1)
                    loss=(prob*target[idx]).sum(1).mean()-.15*(teacher*prob.clamp_min(1.e-8).log()).sum(1).mean()
                    optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
                    if step in (50,150,300):
                        with torch.no_grad():metric=calibrate(model,val)
                        if best is None or metric<best:
                            best=metric;torch.save(dict(mode=mode,seed=seed,step=step,threshold=metric[-1],weights=model.state_dict()),path)
                ck=torch.load(path,map_location=dev,weights_only=True);model.load_state_dict(ck['weights']);model.eval()
                with torch.no_grad():
                    logits=model.logits(*test)
                    prefixes=torch.stack([model.scores(*[v[:,:16+d] for v in test])[:,-1]+.55*(d-8) for d in range(6,10)],1)
                    error=float((prefixes-logits).abs().max());assert error<.0002
                    ensemble.append(prefixes-ck['threshold'])
                receipt[path.name]=dict(sha256=digest(path),validation_cost=best[0],step=ck['step'],threshold=ck['threshold']);prefix_check[path.name]=error
            decisions[kind+'_'+mode]=choice(torch.stack(ensemble).mean(0)).cpu().tolist()
            print(kind,mode,'sealed choices',flush=True)
    lock=dict(utc=datetime.now(timezone.utc).isoformat(),protocol=digest(root/'registration.json'),heads=receipt,choices=decisions,
              singleton_temporal_prefix_max=prefix_check,test_names=[r['name'] for r in spec['test']],source_scale=normal)
    write=heads/'lock.json'
    if write.exists():raise ValueError('Refusing to replace frozen choices')
    write.write_text(json.dumps(lock,sort_keys=True));print('Fresh prediction lock',digest(write),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);a=cli.parse_args();train(a.root)

