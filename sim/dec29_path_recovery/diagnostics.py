"""Matched frozen-weight interventions and prospective visual/latent trace data."""
import numpy as np
import torch
from torch.nn import functional as F
from model import STAGES,norm

@torch.inference_mode()
def frozen_intervention(net,x,mu,sd):
    scores=[];quality=[]
    for chunk in x.split(24):
        z=norm(chunk,mu,sd);h=net.hidden(z);t=torch.as_tensor(STAGES,device=z.device)
        if net.kind.startswith('forecast'):
            old=h[:,t-2];middle=h[:,t];cur=middle+(middle-old)
            delta=net.forecast(h)
            target=.6*(h[:,2:]-h[:,:-2])+.4*((z[:,2:]-z[:,:-2])@net.anchor).clamp(-5,5)
            persist=torch.zeros_like(target)
            lag=torch.cat([torch.zeros_like(h[:,:2]),h[:,2:]-h[:,:-2]],1)[:,:-2]
            err=torch.stack([((p-target)**2).mean((1,2)) for p in (delta[:,:-2],persist,lag)],1)
            quality.extend(err.cpu().tolist())
        else:
            old=h[:,t-4];middle=h[:,t-2];cur=h[:,t]
            old=middle-F.normalize(middle-old,dim=-1);cur=middle+F.normalize(cur-middle,dim=-1)
        scores.extend(net.read_triples(old,middle,cur).cpu().tolist())
    return np.array(scores),quality

@torch.inference_mode()
def trace(net,train,batches,mu,sd):
    hidden=[]
    for c in train.split(32):hidden.append(net.hidden(norm(c,mu,sd)).reshape(-1,64))
    h=torch.cat(hidden);center=h.mean(0);dev=h-center;_,vec=torch.linalg.eigh(dev.T@dev);basis=vec[:,-3:]
    all_rows={}
    for tag,data in batches.items():
        out=[]
        for a in data['x'][:4]:
            z=norm(torch.from_numpy(a.astype('float32'))[None],mu,sd);state=net.hidden(z)[0];cost=net(z)[0].tolist()
            single=(state-center)@basis
            # Coordinate order is fixed inside this model's display; separate fits have separate PCs.
            record=dict(pca=single.flip(1).tolist(),score=cost,pca_explained=float((dev@basis).square().sum()/dev.square().sum()))
            if net.kind=='signed2':record['true_decision_plane']=net.plane(state).tolist()
            if net.kind.startswith('forecast'):record['forecast_pca']=((state+net.forecast(state)-center)@basis).flip(1).tolist()
            out.append(record)
        all_rows[tag]={str(i):row for i,row in zip(data['ids'][:4],out)}
    return all_rows

