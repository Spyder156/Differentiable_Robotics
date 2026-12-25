"""Freeze independent probes for the posterior, innovation, joint state, and fixed filters."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
import torch
from readouts import fit_identity, fit_motor, load_twin, words
from prepare import DATA,protocol
from state_model import VisualState,WIDTH
from state_train import Projector,ema,file_hash,raw


def source_names():
    return ['raw192','ema025']+[f'{k}_s{s}' for s in (11,22,33) for k in ('ema_bandwidth','joint','posterior','innovation')]


class StateSource:
    def __init__(self,root,name,projector=None):
        self.name=name; self.project=projector if projector is not None else Projector(root/'projection.pt'); self.net=None
        if '_s' in name:
            part,seed=name.split('_s');self.part=part
            if part=='ema_bandwidth':self.alpha=json.loads((root/'freeze.json').read_text())['alpha'][seed]
            else:
                state=torch.load(root/'models'/f'state_s{seed}.pt',weights_only=True,map_location='cuda')['state'];self.net=VisualState(state['delta_scale']).cuda().eval();self.net.load_state_dict(state)
        elif name=='ema025':self.part='ema_bandwidth';self.alpha=.25
        elif name=='raw192':self.part='raw'
        else:raise ValueError(name)

    def encode_projected(self,x):
        if self.part=='raw':return x
        if self.part=='ema_bandwidth':return ema(x[None],self.alpha)[0]
        p,i=self.net(x[None]);return self.net.representation(p[0],i[0],self.part)

    @torch.inference_mode()
    def encode(self,x,unused=None):return self.encode_projected(self.project(x))


@torch.inference_mode()
def load_projected(rows,projector):
    out=[]
    for r in rows:
        x,_,a=raw(r);out.append(dict(**r,x=projector(x),a=a.cuda()))
    return out


@torch.inference_mode()
def calibrate_pca(rows,source):
    xs=[]
    for row in rows:
        full=source.encode_projected(row['x']);tt=np.linspace(0,len(full)-1,3,dtype=int);xs.append(full[tt])
    x=torch.cat(xs);mu=x.mean(0);y=x-mu;torch.manual_seed(18021);_,_,axes=torch.pca_lowrank(y,q=min(72,y.shape[1]),center=False,niter=4);axes=axes[:,:64];sd=(y@axes).std(0,unbiased=False).clamp_min(1e-4)
    return dict(mean=mu,basis=axes,std=sd)


@torch.inference_mode()
def reduced(rows,source,pca):
    return [dict(id=r['id'],task=r['task'],a=r['a'],v=(((source.encode_projected(r['x'])-pca['mean'])@pca['basis'])/pca['std']).clamp(-8,8)) for r in rows]


def run(previous,root):
    freeze=json.loads((root/'freeze.json').read_text());out=root/'probes';out.mkdir(exist_ok=True)
    if file_hash(root/'projection.pt')!=freeze['projection']:raise ValueError('Projection changed')
    for name,key in freeze['weights'].items():
        if file_hash(root/'models'/name)!=key:raise ValueError('State model changed')
    torch.set_float32_matmul_precision('high');projector=Projector(root/'projection.pt');splits,_=protocol(previous);tr=load_projected(splits['train'],projector);va=load_projected(splits['validation'],projector);lang=words();t0=load_twin('train');v0=load_twin('validation')
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:am,asd=[torch.from_numpy(f[k]).cuda() for k in ('a_mean','a_std')]
    files={};locked={}
    for name in source_names():
        source=StateSource(root,name,projector);path=out/f'{name}.pt';filter_key=getattr(source,'alpha',None)
        if not path.exists():
            if filter_key in locked and filter_key is not None:path.write_bytes(locked[filter_key].read_bytes())
            else:
                pca=calibrate_pca(tr,source);train=reduced(tr,source,pca);val=reduced(va,source,pca);error,step,model=fit_motor(train,val,lang,am,asd);ident=fit_identity(source,t0,v0)
                ck=dict(pca={k:v.cpu() for k,v in pca.items()},model=model,identity=ident,motor_step=step,validation_mae=error,am=am.cpu(),sd=asd.cpu());tmp=path.with_suffix('.part');torch.save(ck,tmp);tmp.replace(path);print('probe',name,step,error,flush=True)
        if filter_key is not None:locked[filter_key]=path
        files[name]=file_hash(path)
    tmp=root/'probe_freeze.tmp';tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),encoder_freeze=file_hash(root/'freeze.json'),weights=files,source_only=True),indent=2));tmp.replace(root/'probe_freeze.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
