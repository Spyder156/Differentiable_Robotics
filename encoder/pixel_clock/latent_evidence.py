"""Project genuine source-trained mixed trajectories and render motor-cost image sensitivities."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from pixel_clock_model import MODES,PixelClock,probabilities
from train import read_data,sha


def hidden(net,raw,z,q,prev):
    pix=net.vision(raw);ctx=((net.context(z,q,prev)-net.mu)/net.sd).clamp(-7,7)
    return pix,net.proj(net.rnn(net.mix(torch.cat((ctx,pix),-1)))[0])


def pca(x):
    m=x.mean(0);y=x-m
    vals,vec=torch.linalg.eigh(y.T@ y/(len(y)-1));v=vec[:,-3:].flip(1)
    for j in range(3):
        if v[v[:,j].abs().argmax(),j]<0:v[:,j]*=-1
    return m,v,float(vals[-3:].sum()/vals.sum())


def run(root):
    rows,raw,z,q,prev,_,cost=read_data(root)
    src=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train'],device='cuda')
    test=torch.tensor([i for i,r in enumerate(rows) if r['split']=='test'],device='cuda')
    lock=json.loads((root/'models/L8/native_lock.json').read_text());out={}
    for mode in MODES:
        p=root/'models/L8'/(mode+'_s11.pt')
        if sha(p)!=lock['weights'][mode]:raise ValueError('Model hash mismatch')
        ck=torch.load(p,weights_only=True,map_location='cuda');net=PixelClock(mode).cuda().eval();net.load_state_dict(ck['state'])
        with torch.no_grad():
            features=[hidden(net,raw[i],z[i],q[i],prev[i]) for i in src.split(16)]
            transforms=[pca(torch.cat([v[k].flatten(0,1) for v in features]).double()) for k in range(2)]
            target=[hidden(net,raw[i],z[i],q[i],prev[i]) for i in test.split(16)]
            for j,k in enumerate(('visual','mixed')):
                m,v,expl=transforms[j];out[mode+'_'+k]=((torch.cat([w[j] for w in target]).double()-m)@v).float().cpu().numpy()
                out[mode+'_'+k+'_explained']=expl
        sal=[];strength=[];net.rnn.train()
        for i in test.split(8):
            image=raw[i].float().div(255).detach().requires_grad_(True)
            loss=(probabilities(net.logits(image,z[i],q[i],prev[i]))*cost[i]).sum()
            grad=torch.autograd.grad(loss,image)[0].abs().sum(-1);strength.append(grad.flatten(1).norm(dim=1).detach().cpu().numpy())
            pooled=F.avg_pool2d(grad.flatten(0,1)[:,None],4)[:,0].reshape(len(i),25,16,16)
            norm=pooled.flatten(1).quantile(.995,1)[:,None,None,None].clamp_min(1e-12)
            sal.append((255*(pooled/norm).clamp(0,1)).round().byte().cpu().numpy())
        out[mode+'_saliency']=np.concatenate(sal);out[mode+'_gradient_norm']=np.concatenate(strength)
    np.savez_compressed(root/'results/latent_evidence.npz',**out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');run(a.root)
