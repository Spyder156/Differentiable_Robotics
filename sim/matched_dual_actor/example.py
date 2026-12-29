"""Freeze source PCA axes and export the first validation demonstration to the local viewer."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from model import ActorPolicy
from train import Demos, write


def axes(train,test):
    tr=train.double();mean=tr.mean(0);u=tr-mean
    eigen,basis=torch.linalg.eigh(u.T@u)
    base=basis[:,-3:].flip(-1)
    peak=base.abs().argmax(0)
    sign=base[peak,torch.arange(3,device=base.device)].sign()
    scores=((test.double()-mean)@(base*sign)).float()
    return dict(xyz=scores.cpu().numpy().round(5).tolist(),preserved_variance=float(eigen[-3:].sum()/eigen.clamp_min(0).sum()))


@torch.inference_mode()
def run(root):
    b=Demos(root/'data')
    first=int(b.eligible['validation'][0]);length=int(b.high[first])-first+1
    val=torch.arange(first,first+length,device='cuda')
    rng=torch.Generator(device='cuda').manual_seed(66652)
    source=b.draw('train',2048,rng)
    raw={}
    for k in ('front','wrist'):
        raw[k]=axes(b.rows[k][source].flatten(1),b.rows[k][val].flatten(1))
    out=dict(episode=388,task=int(b.tasks[first]),length=length,unit='demonstration frames',raw=raw,
             expert=b.rows['a'][val].float().cpu().numpy().round(5).tolist(),models={})
    for name in ('fixed','direct','turn'):
        model=ActorPolicy.load(root/'models'/f'{name}_11.pt')
        m=model.model
        baseline=[]
        for ids in source.split(40):
            c,_=b.batch(ids)
            baseline.append(m.encode(*(x[:,:12] for x in c[:4]),c[-1])[:,-1])
        pos=[];action=[];schedule=[];utility=[];age=[];attempt=[]
        for t in range(length):
            i=first+t
            q=b.rows['q'][i];p=b.rows['a'][i-1] if t else torch.zeros(7,device='cuda')
            y,info=model.step(*(b.rows[c][i].cpu().numpy()for c in ('front','wrist')),q.cpu().numpy(),p.cpu().numpy(),
                              b.text[b.tasks[i]].cpu().numpy(),t)
            action.append(y.tolist());pos.append(info['state']);schedule.append(int(info['start']));utility.append(info['utility']);age.append(info['age'])
            if info['start']:attempt.append({'tick':t,'proposal':info['plan'].round(4).tolist()})
        out['models'][name]=dict(state=axes(torch.cat(baseline),torch.tensor(np.stack(pos),device='cuda')),
             action=np.array(action).round(5).tolist(),start=schedule,utility=utility,age=age,plans=attempt)
    write(root/'example.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');run(a.root)
