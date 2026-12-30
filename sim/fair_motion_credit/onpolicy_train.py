"""Compare real new on-policy credit to the same sensory training stream with that credit masked."""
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
from pixel_model import PixelActor
from calibrate import calibrate,encode
from fit_remote import send,checkpoint
from learning import Dataset,SEEDS,STEPS,architecture,grad_diagnostic,metrics,kl_exact,rank,tensor_sha


class Margins(Dataset):
    def forward(self,m,ix,donor=None):
        u,h,a=super().forward(m,ix,donor)
        return u-m.threshold,h,a


def fit(base,data,fit_old,fit_new,val_new,mode,seed,teach):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    m,opt=architecture(base,mode,'joint_binary')
    original=copy.deepcopy(m).eval().requires_grad_(False)
    y=data.y[:,:2];idx=np.r_[fit_old,fit_new];selected=None;best=(-1.,0);history=[];stream=hashlib.sha256()
    sig=fit_new[(y[fit_new,0]!=y[fit_new,1]).cpu().numpy()]
    eidx=sig[:12] if len(sig) else fit_new[:12]
    dlabels=y.clone()
    if not teach:dlabels[fit_new,0]=dlabels[fit_new,1]
    grad=grad_diagnostic(m,data,eidx,dlabels)
    with torch.no_grad():baseline=data.predict(m,idx)[0]
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            train_score=data.predict(m,fit_new)[0];v=data.predict(m,val_new)[0]
            met=metrics(v,y[val_new])
            history.append(dict(step=step,onpolicy_fit=metrics(train_score,y[fit_new]),onpolicy_validation=met))
            key=(met['expected'],-step)
            if key>best and (len(sig) or step==0):
                best=key;selected={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if step==STEPS[-1]:break
        sub=np.r_[rng.choice(fit_old,12),rng.choice(fit_new,12)]
        stream.update(sub.astype('<i8').tobytes())
        u,_,_=data.forward(m,sub)
        with torch.no_grad():ref,_,_=data.forward(original,sub)
        adv=dlabels[sub,0]-dlabels[sub,1]
        loss=-(adv*u.sigmoid()).mean()+.04*kl_exact(u,ref).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in m.parameters() if p.requires_grad),2.)
        opt.step()
    m.load_state_dict(selected);scores,h,_=data.predict(m,idx)
    meta=dict(mode=mode,seed=seed,treatment='new_return' if teach else 'masked',selected=-best[1],curve=history,
        original_fit=len(fit_old),onpolicy_fit=len(fit_new),onpolicy_validation=len(val_new),informative_new=len(sig),
        stream=stream.hexdigest(),pure_new_gradient=grad,rank=rank(h),score_change_mean=float((scores-baseline).abs().mean()),
        source_threshold=float(original.threshold),primary_motor_separate=True)
    return m,meta


def run(parent_path):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    n=struct.unpack('>Q',sys.stdin.buffer.read(8))[0];assert 0<n<900_000_000;arr=sys.stdin.buffer.read(n);assert len(arr)==n
    bundle={}
    with tarfile.open(fileobj=io.BytesIO(arr),mode='r:') as archive:
        for e in archive:
            data=archive.extractfile(e).read()
            if e.name.endswith('.npz'):
                with np.load(io.BytesIO(data)) as d:bundle[e.name]=dict(d)
            elif e.name.endswith('.pt'):bundle[e.name]=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
            else:bundle[e.name]=json.loads(data)
    cfg=bundle['configuration.json'];old=bundle['old.npz'];new=bundle['new.npz']
    sens={k:np.concatenate([old[k],new[k]])for k in old}
    rewards={k:np.concatenate([bundle['old_reward.npz'][k],bundle['new_reward.npz'][k]])for k in ('ids','reward')}
    data=Margins(sens,rewards);nold=len(old['id'])
    fo=data.fit[data.fit<nold];fn=data.fit[data.fit>=nold];vn=data.valid[data.valid>=nold]
    assert len(fn)>0 and len(vn)>0
    motor=PixelActor('fixed').cuda().eval();motor.load_state_dict(torch.load(parent_path,map_location='cpu',weights_only=True)['state'])
    tapes=[x for k,x in sorted(bundle.items()) if k.startswith('rates/')]
    with torch.inference_mode():plans=[motor.native(motor.forecasts(encode(motor,t)[:,-1]))for t in tapes]
    for seed in SEEDS:
        for mode in ('direct','turn'):
            warm=bundle[f'{mode}_{seed}.pt']['state']
            for teach in (True,False):
                cond='new_return' if teach else 'masked';name=f'{cond}_{mode}_{seed}'
                if name in cfg['resume']:continue
                print(name,flush=True)
                model,meta=fit(warm,data,fo,fn,vn,mode,seed,teach)
                meta['rate']=calibrate(model,tapes,plans)
                meta['sha256']=send(name+'.pt',checkpoint(model.state_dict(),mode,'joint_binary',seed))
                meta['inputs']=cfg['input_sha'];send(name+'.json',(json.dumps(meta,allow_nan=False)+'\n').encode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);run(p.parse_args().parent)
