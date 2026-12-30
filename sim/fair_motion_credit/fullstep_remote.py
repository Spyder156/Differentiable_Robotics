"""Source-calibrate retained terminal-step clocks and decompose their true objective gradients."""
import copy
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import torch
from calibrate import calibrate,encode
from fit_remote import receive,send,checkpoint
from learning import Dataset,architecture,paramscope,kl_exact,source_display_projection
from pixel_model import PixelActor


def gradient_terms(model,reference,data,recipe):
    params=[(n,p)for n,p in model.named_parameters()if p.requires_grad]
    names=['terminal','kl','distillation'];sums=[[torch.zeros_like(p) for _,p in params]for _ in names]
    losses=[0.]*len(names);fit=data.fit
    for i in range(0,len(fit),24):
        ix=fit[i:i+24];u,_,forecast=data.forward(model,ix)
        with torch.no_grad():base,_,teacher=data.forward(reference,ix)
        y=data.y[ix,:2];n=len(fit)
        terms=[-((y[:,0]-y[:,1])*u.sigmoid()).sum()/n,.04*kl_exact(u,base).sum()/n]
        if recipe=='unified_binary':terms.append(.5*((forecast-teacher).square().mean((1,2))).sum()/n)
        for j,v in enumerate(terms):
            losses[j]+=float(v.detach())
            der=torch.autograd.grad(v,[p for _,p in params],allow_unused=True,retain_graph=j+1<len(terms))
            for target,g in zip(sums[j],der):
                if g is not None:target.add_(g.detach())
    groups={}
    for group in ('all','clock','image','mixer','motor'):
        idx=[j for j,(k,p)in enumerate(params) if group=='all' or paramscope(k)==group]
        def dot(g,h):return sum(float((g[j]*h[j]).sum())for j in idx)
        aux=[v+w for v,w in zip(sums[1],sums[2])]
        t=dot(sums[0],sums[0])**.5;a=dot(aux,aux)**.5
        groups[group]=dict(terminal_l2=t,kl_l2=dot(sums[1],sums[1])**.5,distillation_l2=dot(sums[2],sums[2])**.5,
           auxiliary_l2=a,terminal_auxiliary_cosine=dot(sums[0],aux)/(t*a) if min(t,a)>1e-10 else None)
    return dict(fit=len(fit),loss_terms=dict(zip(names,losses)),groups=groups)


def run(path):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    bundle=receive();cfg=bundle['configuration.json'];data=Dataset(bundle['sensor.npz'],bundle['rewards.npz'])
    base=torch.load(path,map_location='cpu',weights_only=True)['state']
    parent=PixelActor('fixed').cuda().eval();parent.load_state_dict(base)
    tapes=[v for k,v in sorted(bundle.items())if k.startswith('rates/')]
    with torch.no_grad():plans=[parent.native(parent.forecasts(encode(parent,t)[:,-1]))for t in tapes]
    payloads={}
    for name,sha in cfg['files'].items():
        n=struct.unpack('>Q',sys.stdin.buffer.read(8))[0];raw=sys.stdin.buffer.read(n);assert hashlib.sha256(raw).hexdigest()==sha
        payloads[name]=raw
    for name,raw in payloads.items():
        sha=cfg['files'][name]
        c=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        mode,recipe=c['mode'],c['recipe']
        model,_=architecture(c['state'],mode,recipe)
        ref,_=architecture(base,mode,recipe)
        with torch.no_grad():ref.offset.sub_(data.predict(ref,data.fit)[0].median())
        result=dict(file=sha,mode=mode,recipe=recipe,gradient=gradient_terms(model,ref,data,recipe))
        if recipe=='joint_binary':
            result['rate']=calibrate(model,tapes,plans)
            result['display_source_pca']=source_display_projection(model,data)
            result['sha256']=send(name+'.pt',checkpoint(model.state_dict(),mode,recipe,11))
        send(name+'.json',(json.dumps(result,allow_nan=False)+'\n').encode())


if __name__=='__main__':run(Path(sys.argv[1]))
