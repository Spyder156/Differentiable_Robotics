"""A source-only native policy-gradient update from repeated stochastic clock deployments."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from clock import Clock
from train_actor import digest,atomic
from native_engine import TRAIN,VAL


def observed(path):
    with np.load(path) as f:
        success=int(f['success']);steps=int(f['steps']);horizon=220 if str(f['suite'])=='spatial' else 280 if str(f['suite'])=='object' else 300
        reward=success*(1+.15*(1-steps/horizon))
        return reward,steps,success


def trialset(folder,cases,repeats):
    return [(folder/f'{s}_{t}_{i}_r{r}.npz',(s,t,i,r)) for s,t,i in cases for r in range(repeats)]


def adapt(root,bank,kind,model,th,source_sha,native):
    """All trajectories and calibration surfaces are sealed prior to any test use."""
    label=f'{bank.variant}_{bank.seed}_{kind}';out=root/'episodic';out.mkdir(exist_ok=True)
    dst=out/(label+'.pt');receipt=dst.with_suffix('.json')
    if receipt.exists():return
    train=root/'native/train'/label;cal=root/'native/calibration'/label
    for repeat in range(2):native.run(bank,kind,model,th,source_sha,TRAIN,train,repeat=repeat,stochastic=True)
    files=trialset(train,TRAIN,2);reward={k:observed(p)[0] for p,k in files}
    pack=[];paired=[]
    for p,(s,t,i,r) in files:
        advantage=(reward[s,t,i,r]-reward[s,t,i,1-r])/2
        paired.append(advantage)
        with np.load(p) as a:
            if str(a['actor'])!=bank.ck or str(a['clock'])!=source_sha:raise ValueError('Wrong rollout ancestry')
            probs=a['hazards'];mask=np.isfinite(probs)
            if not mask.any():continue
            calls=np.zeros(len(probs));calls[a['calls']]=1
            n=(len(probs)+19)//20;obs=np.pad(a['codes'],((0,n*20-len(probs)),(0,0))).reshape(n,20,-1)
            valid=np.flatnonzero(mask);pack.append((torch.tensor(obs,device='cuda').float(),torch.tensor(valid,device='cuda'),torch.tensor(calls[mask],device='cuda').float(),torch.tensor(probs[mask],device='cuda').float(),advantage))
    candidate=Clock(kind).cuda();candidate.load_state_dict(model.state_dict());opt=torch.optim.AdamW(candidate.parameters(),lr=.00025,weight_decay=.0001)
    moves=sum(v!=0 for v in paired)
    if moves:
        for step in range(18):
            obj=0.
            for obs,valid,action,old,adv in pack:
                z=(candidate(obs)-th).flatten()[valid];logp=-F.binary_cross_entropy_with_logits(z,action,reduction='none')
                oldlog=-F.binary_cross_entropy(old.clamp(1e-5,1-1e-5),action,reduction='none')
                ratio=(logp-oldlog).clamp(-3,3).exp()
                kl=F.binary_cross_entropy_with_logits(z,old,reduction='mean')-F.binary_cross_entropy(old.clamp(1e-5,1-1e-5),old,reduction='mean')
                obj=obj+(-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()+.06*kl)/len(pack)
            opt.zero_grad(set_to_none=True);obj.backward();torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.);opt.step()
    candidate.eval();candidate_path=out/(label+'.candidate.pt')
    if not candidate_path.exists():torch.save(dict(weights=candidate.state_dict(),threshold=th),candidate_path)
    else:candidate.load_state_dict(torch.load(candidate_path,weights_only=True)['weights'])
    native.run(bank,kind,model,th,source_sha,VAL,cal/'base')
    if moves:native.run(bank,kind,candidate,th,digest(candidate_path),VAL,cal/'adapted')
    base=[observed(p) for p,k in trialset(cal/'base',VAL,1)]
    new=[observed(p) for p,k in trialset(cal/'adapted',VAL,1)] if moves else list(base)
    # Prioritize exact goal count, then speed of successful episodes. Retain prior on ties.
    def key(v):return (sum(x[2] for x in v),-sum(x[1]*x[2] for x in v))
    promoted=key(new)>key(base);existing=candidate_path if promoted else root/'routers'/(label+'.pt')
    temp=dst.with_suffix('.part');temp.write_bytes(existing.read_bytes());temp.replace(dst)
    atomic(receipt,dict(weights=digest(dst),actor_sha256=bank.ck,offline=source_sha,adapted=digest(candidate_path),
        selection='native adapted' if promoted else 'offline anchor',native_training_episodes=len(files),effective_reward_nonzero=moves,
        train_return=reward_to_list(reward),validation_base=key(base),validation_adapted=key(new),threshold=th,
        predeclared_selection='validation goal count then successful-episode duration; identical outcomes retain anchor'))


def reward_to_list(reward):
    return [dict(suite=s,task=t,init=i,repeat=r,value=v) for (s,t,i,r),v in reward.items()]
