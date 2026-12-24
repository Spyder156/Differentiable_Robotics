"""Learn causal geometric stopping from group-excluded continuation-policy returns."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import cpu_transform,fit_transform,load_history,make_batch,read_manifest
from policy import BranchPolicy
from twin_gate import calibration,uniform_tie

STEPS=(1,3,5,8)
SEEDS=(11,22,33)


def get_batch(root,ids,transform=None):
    row_order=[(uid,i,step) for uid in ids for i,step in enumerate(STEPS)]
    histories=[load_history({'path':f'prefixes/{uid}_t{step:02d}.npz'},root,root/'features','inertia') for uid,_,step in row_order]
    if transform is None:
        torch.manual_seed(1717);transform=fit_transform(histories,24,'cuda')
    return make_batch(histories,transform,[stage for _,stage,_ in row_order]),transform


def fit(batch,config,target,path,transform):
    y=torch.as_tensor(target.flatten(),device='cuda',dtype=torch.float32)
    models=[]
    for seed in SEEDS:
        torch.manual_seed(seed);model=BranchPolicy(**config).cuda();rng=np.random.default_rng(seed)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        for _ in range(400):
            idx=rng.choice(len(y),48,replace=False);mini={k:v[idx] for k,v in batch.items()}
            s,_,aux=model(**mini);adv=y[idx];gap=adv[:,None]-adv[None,:];valid=gap>.00001
            pairwise=F.softplus(-8*(s[:,None]-s[None,:])[valid]);weight=gap[valid]
            loss=(pairwise*weight).sum()/weight.sum().clamp_min(1.e-5)+.1*aux
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        models.append(model.eval())
    tmp=path.with_suffix('.part');torch.save(dict(config=config,transform=cpu_transform(transform),seeds=list(SEEDS),
                   models=[m.state_dict() for m in models],steps=list(STEPS),updates=400),tmp);tmp.replace(path)
    return models


@torch.inference_mode()
def scores(models,batch):
    # The model processes each history independently. Future opportunities are never inputs.
    return torch.stack([m(**batch)[0] for m in models]).mean(0).reshape(-1,len(STEPS)).cpu().numpy()


def bound(ids,scores):
    return calibration([{'id':i,'score':float(s)} for i,s in zip(ids,scores)],.5)


def allowed(cut,uid,score):
    return (float(score),uniform_tie(uid))>=(cut['threshold'],cut['tie'])


def run(base):
    source=base/'stopping';timing=base/'timing';root=source/'learned_turn';lock=root/'lock';root.mkdir(exist_ok=True);lock.mkdir(exist_ok=True)
    if (lock/'freeze.json').exists():raise FileExistsError('Time decisions are already frozen')
    with np.load(source/'lock/targets.npz',allow_pickle=False) as z:
        train=list(map(str,z['trial_id']));wait=z['advantage'];price=float(z['price'])
    rewards=np.stack([json.loads((source/'train_rewards'/f'{uid}.json').read_text())['rewards'] for uid in train]);gain=rewards[:,1:]-rewards[:,:1]
    if wait.shape!=(240,4) or gain.shape!=(240,4):raise ValueError('Incomplete train targets')
    val=sorted({r['trial_id'] for r in read_manifest(timing/'validation.jsonl')});test=sorted({r['trial_id'] for r in read_manifest(timing/'test.jsonl')})
    if len(val)!=64 or len(test)!=96 or len(set(train+val+test))!=400:raise ValueError('Invalid cohort split')
    batch,transform=get_batch(source,train);vb,_=get_batch(timing,val,transform);tb,_=get_batch(timing,test,transform)
    records=[];temporal=[];cuts={};hashes={}
    for mode,utility in [('wait',wait),('fixed',gain)]:
        for method in ['geometry','ranked']:
            name=f'{mode}_{method}';ck=root/f'{name}.pt';cfg=dict(vision_dim=batch['vision'].shape[-1],robot_dim=batch['robot'].shape[-1],goals=4,sensors='both',method=method)
            models=fit(batch,cfg,utility,ck,transform);vs=scores(models,vb);ts=scores(models,tb)
            hashes[name]=sha256(ck.read_bytes()).hexdigest()
            for j,uid in enumerate(test):
                temporal.extend(dict(policy=name,trial_id=uid,lift_step=t,score=float(s)) for t,s in zip(STEPS,ts[j]))
            if mode=='wait':
                # At least one causal crossing iff the maximum crosses. Use this
                # equivalence on calibration histories to set the trial-level budget.
                cuts[name]=bound(val,vs.max(1));cut=cuts[name]
                for uid,history in zip(test,ts):
                    decision=next((s for s,x in zip(STEPS,history) if allowed(cut,uid,x)),0)
                    records.append(dict(policy=name,trial_id=uid,lift_step=decision))
            else:
                for i,step in enumerate(STEPS):
                    fixed=f'{name}_{step}';cuts[fixed]=bound(val,vs[:,i]);cut=cuts[fixed]
                    records.extend(dict(policy=fixed,trial_id=uid,lift_step=(step if allowed(cut,uid,x) else 0)) for uid,x in zip(test,ts[:,i]))
            print('fitted',name,flush=True)
    for key,values in [('choices',records),('scores',temporal)]:
        path=lock/f'{key}.jsonl';tmp=path.with_suffix('.part');tmp.write_text(''.join(json.dumps(r)+'\n' for r in values));tmp.replace(path)
    freeze=dict(utc=datetime.now(timezone.utc).isoformat(),choices_sha256=sha256((lock/'choices.jsonl').read_bytes()).hexdigest(),scores_sha256=sha256((lock/'scores.jsonl').read_bytes()).hexdigest(),
                training_targets_sha256=sha256((source/'lock/targets.npz').read_bytes()).hexdigest(),clone_step_price=price,model_sha256=hashes,thresholds=cuts,
                train_trials=240,val_trials=64,test_trials=96,selection='kernel cross-fitted wait labels; all thresholds determined by 50% trial call rate on validation',seeds=list(SEEDS))
    path=lock/'freeze.json';tmp=path.with_suffix('.part');tmp.write_text(json.dumps(freeze,indent=2));tmp.replace(path);print('sealed',len(records),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);run(p.parse_args().base)
