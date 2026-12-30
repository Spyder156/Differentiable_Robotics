"""Measure the literal cutter's actual three plan-conditioned states around each observed decision."""
import hashlib
import io
import json

import numpy as np
import torch

from bank import LANG
from contact_extract import read_packet, write_packet
from curvature import CurvaturePolicy
from demo_metrics import origin_schedule
from model import HISTORY
from pixels import DESIGN,read
from quota_remote import representation,utility


@torch.inference_mode()
def trace(model,row,text,first=None,length=None):
    rgb,q,a=read(row);prev=np.concatenate((a[:1]*0,a[:-1]));sl=slice(first,None if length is None else first+length)
    rgb,q,a,prev=rgb[sl],q[sl],a[sl],prev[sl];n=len(a);dev='cuda'
    h=representation(model,rgb,torch.tensor(q,device=dev),torch.tensor(prev,device=dev),text[row['task']]);p=model.native(model.forecasts(h))
    table=utility(model,h,p);threshold=float(model.threshold);starts=origin_schedule(table,n,threshold,True);ix=np.arange(n)
    old=starts[(np.searchsorted(starts,ix,side='left')-1).clip(min=0)];age=ix-old;t=torch.arange(n,device=dev)
    age_t=torch.tensor(age,device=dev)[:,None];hs=h[(t[:,None]+torch.arange(1-HISTORY,1,device=dev)).clamp_min(0)];active=p[old];capture=[]
    def hook(_,args,out):capture.append(args[0][...,:h.shape[-1]]+out)
    handle=model.path.register_forward_hook(hook)
    try:v=model.logit(hs,torch.full_like(age_t,HISTORY-1),age_t,active).flatten()
    finally:handle.remove()
    assert len(capture)==1;tri=capture[0][:,0];d=tri[:,1:]-tri[:,:-1];mag=d.norm(dim=-1);valid=(mag>1e-5).all(1)
    direction=d/mag.clamp_min(1e-5)[:,:,None];bend=(direction[:,1]-direction[:,0]).norm(dim=-1)*valid.float();difference=float((v-6*(bend-1)).abs().max())
    assert difference<2e-5;eligible=(age>=3)&(age<20);assert np.allclose(v.cpu().numpy()[eligible],table[ix[eligible],age[eligible]],atol=5e-5)
    degree=torch.rad2deg(torch.acos((direction[:,0]*direction[:,1]).sum(-1).clamp(-1,1)));degree=degree.cpu().numpy();valid=valid.cpu().numpy();p=p.cpu().numpy();score=v.cpu().numpy();benefits=[]
    for i,start_at in enumerate(old):
        horizon=min(5,n-i,20-age[i]);
        if horizon<1:benefits.append(None);continue
        truth=a[i:i+horizon];cont=p[start_at,age[i]:age[i]+horizon];fresh=p[i,:horizon]
        cost=lambda x:np.abs(x[:,:6]-truth[:,:6]).mean()+.35*np.mean(x[:,6]!=truth[:,6]);benefits.append(float(cost(cont)-cost(fresh)))
    return tri.cpu().numpy(),dict(origin=old.tolist(),age=age.tolist(),starts=starts.tolist(),threshold=threshold,threshold_degrees=float(np.degrees(2*np.arcsin(np.clip((threshold/6+1)/2,0,1)))),angle_degrees=[float(v)if ok else None for v,ok in zip(degree,valid)],score=score.tolist(),eligible=eligible.tolist(),hindsight_five_commands=benefits,max_rule_error=difference)


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(read_packet());design=json.loads(DESIGN.read_text())['splits'];lookup={r['id']:r for rows in design.values()for r in rows};out={}
    with np.load(LANG)as z:text=torch.from_numpy(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f')).cuda()
    for name,digest in cfg['weights'].items():
        raw=read_packet();assert hashlib.sha256(raw).hexdigest()==digest;m=CurvaturePolicy.load(io.BytesIO(raw)).model;del raw;ref=[]
        for r in cfg['source']:
            tri,_=trace(m,lookup[r['id']],text,r['first'],20);ref.append(tri[7:,-1]);
        ref=np.concatenate(ref).astype('d');mean=ref.mean(0);vals,v=np.linalg.eigh((ref-mean).T@(ref-mean));axes=v[:,-3:][:,::-1].copy();axes*=np.sign(axes[np.abs(axes).argmax(0),np.arange(3)])[None];explained=(vals[-3:][::-1]/vals.clip(min=0).sum()).tolist();scores={}
        for c in cfg['cases']:
            tri,r=trace(m,lookup[c['id']],text);actual=(tri-mean)@axes;r['xyz_triple']=actual.round(5).tolist();scores[str(c['id'])]=r
        out[name]=dict(cases=scores,source_frames=len(ref),explained=explained)
    write_packet('measurements.json',json.dumps(out,allow_nan=False).encode())


if __name__=='__main__':main()
