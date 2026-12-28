"""Freeze a common source basis for displaying camera features; the policy still uses all coordinates."""
import argparse
from pathlib import Path

import numpy as np
import torch
from joint import Tail, Windows, features
from study import Policy, HISTORY

@torch.inference_mode()
def export(root):
    ds=Windows(root)
    picked=ds.train[np.linspace(0,len(ds.train)-1,75,dtype=int)]
    source=ds.fields['z'][picked,::6].float()
    patches=source[...,256:].reshape(-1,128)
    mu=patches.mean(0)
    _,basis=torch.linalg.eigh((patches-mu).T@(patches-mu))
    basis=basis[:,-3:].flip(1)
    # A deterministic sign per axis keeps rerenders stable.
    basis*=basis[basis.abs().argmax(0),torch.arange(3,device='cuda')].sign()
    projected=(patches-mu)@basis
    low,high=torch.quantile(projected,torch.tensor([.02,.98],device='cuda'),dim=0)
    out={}
    for task in (0,3,8):
        ids=ds.test[ds.index[ds.test,1]==task];i=ids[len(ids)//2]
        t,row=ds.route[i]
        with np.load(root/'shards'/f'task_{t}.npz') as f:out[f'rgb{task}']=f['rgb'][row,HISTORY:]
        out[f'index{task}']=ds.index[i]
        for phase in ('frozen','joint'):
            ck=torch.load(root/'models'/f'{phase}_geometry_11.pt',map_location='cuda',weights_only=True)
            tail=None
            if phase=='joint':
                tail=Tail(features(root));tail.load_state_dict(ck['camera'])
            pars=ck['motor']
            net=Policy({k:pars[k] for k in ('zm','zs','qm','qs','am','ast')},ds.words.shape[1]).cuda()
            net.load_state_dict(pars);net.eval()
            z,q,prev,instruction,cmd=ds.batch([i],tail)
            score,di,tok,h=net.observe(z,q,prev,instruction);_,cut=net.distribution(score,di,'geometry')
            grid=z[0,HISTORY:,256:].reshape(-1,4,4,128)
            colors=((((grid-mu)@basis-low)/(high-low).clamp_min(1e-7)).clamp(0,1)*255).byte()
            name=phase+str(task)
            out[name+'_grid']=colors.cpu().numpy();out[name+'_turn']=score[0].cpu().numpy();out[name+'_cut']=int(cut)
            out[name+'_gripper']=cmd[0,:,6].cpu().numpy()
    var=((patches-mu)@basis).var(0).sum()/(patches-mu).var(0).sum()
    out['source_color_variance']=float(var)
    np.savez_compressed(root/'feature_examples.npz',**out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);export(a.root)
