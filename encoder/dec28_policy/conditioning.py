"""Measure causal sensory use on disjoint real demonstration histories with task-matched donors."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from policy import Actor,K
from train_actor import Bank,ROOT,SEEDS,REPRS,language,digest,atomic


def donor_index(bank, rows):
    tasks={}
    for j,r in enumerate(rows):tasks.setdefault(r['task'],[]).append(j)
    idx=torch.arange(bank.n,device='cuda')
    for group in tasks.values():
        if len(group)<2:
            i,n=bank.ranges[group[0]];idx[i:i+n]=-1;continue
        for k,j in enumerate(group):
            i,n=bank.ranges[j];offset,m=bank.ranges[group[(k+1)%len(group)]]
            idx[i:i+n]=offset+torch.arange(n,device='cuda')*(m-1)//max(n-1,1)
    return idx


def evaluate(root,rep,seed,bank,donor,lang,foils,path):
    actor=Actor().cuda().eval();source=root/'models'/f'{rep}_{seed}.pt'
    if digest(source)!=json.loads(source.with_suffix('.json').read_text())['weight']:raise ValueError('Motor identity')
    actor.load_state_dict(torch.load(source,weights_only=True))
    accum={}
    def add(k,v):
        if k not in accum:accum[k]=np.zeros(8)
        accum[k]+=v.cpu().numpy()
    with torch.inference_mode():
        indices=torch.cat([torch.arange(i,i+n,17,device='cuda') for i,n in bank.ranges])
        indices=indices[donor[indices]>=0]
        for ix in indices.split(160):
            v,q,prev,task,a,_,valid=bank.index(ix);dv,dq,dp,*_=bank.index(donor[ix]);y=(a-actor.am)/actor.astd
            values={'intact':(v,q,prev,lang[task]),'camera_donor':(dv,q,prev,lang[task]),
                    'goal_foil':(v,q,prev,lang[foils[task]]),'pose_donor':(v,dq,prev,lang[task]),
                    'previous_command_donor':(v,q,dp,lang[task])}
            for name,args in values.items():
                with torch.autocast('cuda',dtype=torch.bfloat16):z=actor.observe(*args);pred,_,_=actor.plan(z)
                err=(pred.float()-y).abs().mean(-1)
                grip=actor.native(pred.float())[:,:,6];transitions=(a[:,1:,6]*a[:,:-1,6]<0)&valid[:,1:]
                if name=='intact':intact=pred.float()
                changed=(pred.float()-intact).abs().mean(-1)
                counts=[(err*valid).sum(),valid.sum(),(err[:,:4]*valid[:,:4]).sum(),valid[:,:4].sum(),
                        ((grip[:,1:]*a[:,1:,6]>0)&transitions).sum(),transitions.sum(),(changed*valid).sum(),ix.new_tensor(len(ix))]
                add(name,torch.stack(counts).double())
    results={k:dict(all_command_error=float(v[0]/v[1]),next_four_error=float(v[2]/v[3]),
                    gripper_transition_accuracy=float(v[4]/max(1,v[5])),gripper_transitions=int(v[5]),output_change=float(v[6]/v[1]),
                    windows=int(v[7]),targets=int(v[1])) for k,v in accum.items()}
    atomic(path,dict(actor=digest(source),variant=rep,seed=seed,source_sha=digest(Path(__file__)),excluded_singleton_frames=int((donor<0).sum()),results=results))


def run():
    root=ROOT;rows=json.loads((root/'data/design.json').read_text())['splits'];lang=language(root)
    out=root/'conditioning';out.mkdir(exist_ok=True)
    for split in ('validation','unseen'):
        for rep in REPRS:
            bank=Bank(root,rows[split],rep);ids=donor_index(bank,rows[split]);tasks=sorted({r['task'] for r in rows[split]})
            norm=torch.nn.functional.normalize(lang.float(),dim=-1);foils=torch.arange(len(lang),device='cuda')
            for task in tasks:
                other=[j for j in tasks if j!=task]
                foils[task]=other[int((norm[other]@norm[task]).argmax())]
            for seed in SEEDS:
                while not (root/'models'/f'{rep}_{seed}.json').exists():time.sleep(8)
                target=out/f'{split}_{rep}_{seed}.json'
                if not target.exists():evaluate(root,rep,seed,bank,ids,lang,foils,target)
            del bank


if __name__=='__main__':run()
