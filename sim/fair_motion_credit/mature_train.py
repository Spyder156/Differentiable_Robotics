"""Native whole-goal credit on top of mature imitation geometry, holding the motor fixed."""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tarfile

import numpy as np
import torch

from fit_remote import checkpoint,send
from learning import SEEDS,STEPS,architecture,display_projection,grad_diagnostic,kl_exact,metrics,rank,tensor_sha
from onpolicy_train import Margins
from calibrate import calibrate,encode
from pixel_model import PixelActor


def fit(mode,base,data,donors,seed,measured):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model,opt=architecture(base,mode,'joint_binary')
    prior=copy.deepcopy(model).eval().requires_grad_(False)
    reward=data.y[:,:2]
    fit=data.fit;val=data.valid
    groups=[fit[donors[fit]==s]for s in ('direct','turn')]
    assert len(groups[0])==len(groups[1]) and len(groups[0])
    labels=reward.clone()
    if not measured:
        labels[:,0]=labels[:,1]
    signal=fit[(reward[fit,0]!=reward[fit,1]).cpu().numpy()]
    ix=signal[:12] if len(signal) else fit[:12]
    grad=grad_diagnostic(model,data,ix,labels)
    warm=tensor_sha(model.state_dict());stream=hashlib.sha256();trace=[];best=(-1.,0)
    retained=None;selected=None
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            fu=data.predict(model,fit)[0];vu=data.predict(model,val)[0]
            fm=metrics(fu,reward[fit]);vm=metrics(vu,reward[val])
            trace.append(dict(step=step,fit=fm,validation=vm))
            key=(vm['expected'],-step)
            if key>best:
                best=key;selected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if step==60:
                retained={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if step==STEPS[-1]:
            break
        ids=np.concatenate([rng.choice(group,12,replace=True) for group in groups])
        stream.update(ids.astype('<i8').tobytes())
        u,_,_=data.forward(model,ids)
        with torch.no_grad():
            ref,_,_=data.forward(prior,ids)
        gain=labels[ids,0]-labels[ids,1]
        loss=-(gain*u.sigmoid()).mean()+.04*kl_exact(u,ref).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),2.)
        opt.step()
    model.load_state_dict(retained)
    state=tensor_sha(retained)
    differences=[(retained[k].float()-v.detach().cpu().float()).abs().max().item() for k,v in prior.state_dict().items() if v.numel()]
    _,surface,_=data.predict(model,np.r_[fit,val])
    meta=dict(seed=seed,mode=mode,used_updates=60,validation_selected=-best[1],trace=trace,
         warm_state=warm,before_rate_state=state,unrated_equal_to_warm=state==warm,maximum_initial_parameter_change=max(differences),source_order=stream.hexdigest(),
         source_fit=len(fit),source_validation=len(val),informative_fit=len(signal),
         actual_supervision=measured,raw_reward_gradient=grad,mixed_rank=rank(surface),
         display_source_pca=display_projection(model,data))
    return model,selected,meta


def run(parent):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    size=struct.unpack('>Q',sys.stdin.buffer.read(8))[0];assert size<900_000_000
    packet=sys.stdin.buffer.read(size);assert len(packet)==size
    assets={}
    with tarfile.open(fileobj=io.BytesIO(packet),mode='r:')as a:
        for f in a:
            raw=a.extractfile(f).read()
            if f.name.endswith('.npz'):
                with np.load(io.BytesIO(raw))as z:assets[f.name]=dict(z)
            elif f.name.endswith('.pt'):
                assets[f.name]=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            else:assets[f.name]=json.loads(raw)
    cfg=assets['config.json'];sens=assets['sensor.npz']
    data=Margins(sens,assets['rewards.npz'])
    tapes=[v for n,v in sorted(assets.items()) if n.startswith('rates/')]
    assert len(tapes)==30 and set(sens['suite'])<=set(('spatial','object','goal'))
    motor=PixelActor('fixed').cuda().eval()
    motor.load_state_dict(torch.load(parent,weights_only=True,map_location='cpu')['state'])
    with torch.inference_mode():
        proposals=[motor.native(motor.forecasts(encode(motor,t)[:,-1])) for t in tapes]
    for mode in ('direct','turn'):
        warm=assets[mode+'.pt']['state']
        name='warm_'+mode
        if name not in cfg['resume']:
            model=PixelActor(mode).cuda().eval();model.load_state_dict(warm)
            m=dict(seed=11,mode=mode,used_updates=0,threshold=float(model.threshold),warm_state=tensor_sha(warm),
                   source=cfg['inputs'],display_source_pca=display_projection(model,data))
            m['sha256']=send(name+'.pt',checkpoint(model.state_dict(),mode,'joint_binary',11))
            send(name+'.json',(json.dumps(m,allow_nan=False)+'\n').encode())
        for seed in SEEDS:
            for treatment in ('true','masked'):
                name=f'{treatment}_{mode}_{seed}'
                if name in cfg['resume']:continue
                print('Fit',name,flush=True)
                model,selected,meta=fit(mode,warm,data,sens['donor'],seed,treatment=='true')
                meta['selected_state_sha']=send(name+'.selected.pt',checkpoint(selected,mode,'joint_binary',seed))
                meta['rate']=calibrate(model,tapes,proposals)
                meta['source']=cfg['inputs']
                meta['sha256']=send(name+'.pt',checkpoint(model.state_dict(),mode,'joint_binary',seed))
                send(name+'.json',(json.dumps(meta,allow_nan=False)+'\n').encode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path)
    run(p.parse_args().parent)
