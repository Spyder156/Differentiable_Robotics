"""Expose the actual 48-D causal clock trajectory, including the decisions derived from it."""
from pathlib import Path
import json
import numpy as np
import torch
from clock import Clock
from policy import Actor
from train_actor import ROOT,language,atomic


@torch.inference_mode()
def run():
    root=ROOT;parts=json.loads((root/'data/design.json').read_text())['splits'];lang=language(root)
    out=root/'geometry/example.json';e=json.loads(out.read_text());row=next(r for r in parts['unseen'] if r['id']==0)
    for rep in ('dino','predictive','straight'):
        actor=Actor().cuda().eval();actor.load_state_dict(torch.load(root/'models'/f'{rep}_11.pt',weights_only=True))
        r=torch.load(root/'routers'/f'{rep}_11_signed.pt',weights_only=True);clock=Clock('signed').cuda().eval();clock.load_state_dict(r['weights'])
        def encode(row,limit=None):
            sub=slice(0,limit)
            with np.load(root/'data/episodes'/row['file']) as d:
                q=d['q'][sub].astype('float32');prev=np.concatenate([np.zeros((1,7),np.float32),d['a'][sub][:-1].astype('float32')])
                if rep=='dino':v=d['raw'][sub].astype('float32')
                else:
                    with np.load(root/'data'/rep/row['file']) as f:v=f['v'][sub].astype('float32')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                codes=actor.observe(torch.tensor(v,device='cuda')[None],torch.tensor(q,device='cuda')[None],
                                    torch.tensor(prev,device='cuda')[None],lang[row['task']:row['task']+1])[0].float()
            z=[];cuts=[];scores=[]
            for start in range(0,len(codes),20):
                x=codes[start:start+20][None];h,_=clock.memory(clock.stem(x));z.extend(clock.trajectory(h)[0].cpu().numpy())
                s=clock(x)[0,:x.shape[1]].cpu().numpy()-r['threshold'];scores.extend(s.tolist())
                for phase in range(6,min(15,len(s))):
                    if phase==14 or s[phase]>0:cuts.append(start+phase);break
            return np.stack(z),cuts,scores
        train=np.concatenate([encode(a)[0][::15] for a in parts['train'][::9]])
        z,cuts,scores=encode(row,e['length']);mean=train.mean(0);a=train-mean
        _,basis=np.linalg.eigh(a.T@a);basis=basis[:,::-1][:,:3];basis*=np.sign(basis[abs(basis).argmax(0),np.arange(3)])
        d=np.diff(z,axis=0);u=d/np.linalg.norm(d,axis=1,keepdims=True).clip(1e-8)
        eligible=np.arange(2,len(z))%20>=2;angle=np.degrees(np.arccos(np.clip((u[:-1]*u[1:]).sum(1),-1,1)))
        e['models'][rep]['clock']=dict(xyz=np.round((z-mean)@basis,5).tolist(),cuts=cuts,scores=scores,
            turn_median=float(np.median(angle[eligible])),step_median=float(np.median(np.linalg.norm(d,axis=1)[np.arange(1,len(z))%20!=0])),
            variance=float(np.var(a@basis,axis=0).sum()/np.var(a,axis=0).sum()))
    atomic(out,e)


if __name__=='__main__':run()
