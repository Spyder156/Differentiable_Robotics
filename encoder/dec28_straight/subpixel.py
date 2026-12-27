"""Controlled smooth image translations through frozen camera representations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from assay_features import Cameras
from pixel_camera import PixelCamera
from train import atomic, sha


VARIANTS=('float_fp32','sensor8_fp32','float_bf16','sensor8_bf16')
SPACING=(.25,.5,1.,2.)
SMALL=(1.,.5,.25,.125,.0625)


def translated(image,axis,coordinates):
    # Even extension removes the artificial image-border seam of a periodic DFT.
    # A fixed-direction fractional translation of the trigonometric interpolant
    # is analytic before the separately reported 8-bit quantization.
    x=np.moveaxis(np.asarray(image,dtype=np.float64),axis,0)
    n=len(x);extended=np.concatenate([x,x[-2:0:-1]],axis=0)
    freq=np.fft.rfftfreq(len(extended));spectrum=np.fft.rfft(extended,axis=0)
    out=[]
    for shift in coordinates:
        phase=np.exp(-2j*np.pi*freq*shift).reshape(-1,1,1)
        y=np.fft.irfft(spectrum*phase,n=len(extended),axis=0)[:n]
        out.append(np.moveaxis(y,0,axis).astype('float32'))
    return np.stack(out)


def flatten(x):
    return x.float().flatten(1)


@torch.inference_mode()
def encode(rgb,raw,inertia,cont,bf):
    x=rgb.cuda().permute(0,3,1,2).float()/255.
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    def grid(out):
        return F.adaptive_avg_pool2d(out[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)
    found={}
    def record(module,args):found['h']=args[0]
    handle=raw.backbone.encoder.layer[-1].register_forward_pre_hook(record)
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf):
            z=raw.backbone(pixel_values=x).last_hidden_state
            native_raw=torch.cat([z[:,0],grid(z).flatten(1)],1)
            y=inertia.inertia.backbone(pixel_values=x).last_hidden_state
            native_v1=torch.cat([inertia.cls(y[:,0]),inertia.grid(grid(y)).flatten(1)],1)
            adapted=cont.backbone.layernorm(cont.backbone.encoder.layer[-1](found['h']))
        def cells(model,out):
            return torch.cat([((out[:,0].float()-model.mu0)@model.basis0)[:,None],
                         (grid(out).float()-model.mu1)@model.basis1],1)
        raw_cells=cells(raw,z)
        return {'DINO native':native_raw.float(),'INERTIA native':native_v1.float(),
                'DINO policy coordinates':flatten(raw_cells),
                'INERTIA policy coordinates':flatten(inertia.a.from_raw(native_v1.float())),
                'Actual straightened visual tail':flatten(cont.encoder(cells(cont,adapted)))}
    finally:handle.remove()


def measures(features,coords):
    f=np.asarray(features,dtype=np.float64).reshape(len(coords),-1)
    idx={float(v):i for i,v in enumerate(coords)}
    # Use the same central positions for all four coarse differences.
    centers=np.arange(-10,10.001,.25)
    angles=[]
    for step in SPACING:
        left=f[[idx[float(c-step)] for c in centers]];middle=f[[idx[float(c)] for c in centers]];right=f[[idx[float(c+step)] for c in centers]]
        a=middle-left;b=right-middle
        cosine=np.einsum('ij,ij->i',a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1e-20)
        angles.append(float(np.median(np.arccos(np.clip(cosine,-1,1))*180/np.pi)))
    derivatives=[(f[idx[d]]-f[idx[-d]])/(2*d) for d in SMALL]
    drift=[float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20)) for a,b in zip(derivatives,derivatives[1:])]
    path=f[[idx[float(c)] for c in np.arange(-14,14.001,.25)]]
    # Center and decompose on this illustrative translation only; no probe fitting.
    step_norm=np.linalg.norm(np.diff(path,axis=0),axis=1)
    return dict(median_angles=angles,relative_derivative_drift=drift,
                zero_steps=int((step_norm<1e-12).sum()),step_cv=float(step_norm.std()/max(step_norm.mean(),1e-20)))


def example(features,coords):
    z=np.asarray(features,dtype=np.float64).reshape(len(coords),-1)
    use=np.array([np.where(coords==k)[0][0] for k in np.arange(-14,14.001,.25)])
    x=z[use]-z[use].mean(0);u,s,_=np.linalg.svd(x,full_matrices=False)
    return dict(path=(u[:,:3]*s[:3]).round(7).tolist(),variance3=float((s[:3]**2).sum()/max((s**2).sum(),1e-20)))


def run(root):
    out=root/'subpixel';out.mkdir(exist_ok=True)
    scenes=sorted((root/'assay_data/fresh').glob('*.npz'));assert len(scenes)==16
    coords=np.unique(np.concatenate([np.arange(-14.,14.001,.25),SMALL,-np.array(SMALL)]))
    protocol=dict(source=sha(Path(__file__)),scenes={p.stem:sha(p) for p in scenes},
        grid=coords.tolist(),directions=['horizontal','vertical'],spacing=list(SPACING),derivative_halving=list(SMALL),
        precision=list(VARIANTS),camera_checkpoint=sha(root/'pixel/models/lastblock_straight_11.pt'),
        note='Post hoc description on previously inspected 16 native starts. Same last pre-action frame for every encoder. Analytic reflected Fourier translation; optional clipping and 8-bit rounding and BF16 forward measured separately. Source and physical readouts already frozen. No inference of physical task success or cause at specific patch boundaries.')
    lock=out/'protocol.json'
    if lock.exists():assert json.loads(lock.read_text())==protocol
    else:atomic(lock,protocol)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=Cameras(root);cont=PixelCamera(root/'dino',root/'data/projections.npz').cuda().load_continuation(root/'pixel/models/lastblock_straight_11.pt')
    scene_records=[];ex={}
    for p in scenes:
        with np.load(p) as f:im=f['history'][-1]
        for ax,name in [(1,'horizontal'),(0,'vertical')]:
            rgb=translated(im,ax,coords);overflow=float(((rgb<0)|(rgb>255)).mean())
            for var in VARIANTS:
                values=rgb if var.startswith('float') else rgb.clip(0,255).round()
                rec={'Image pixels':measures(values,coords)};all_codes={}
                for chunk in np.array_split(values,(len(values)+15)//16):
                    code=encode(torch.from_numpy(chunk),c.raw,c,cont,var.endswith('bf16'))
                    for key,v in code.items():all_codes.setdefault(key,[]).append(v.cpu().numpy())
                for key,parts in all_codes.items():
                    features=np.concatenate(parts);rec[key]=measures(features,coords)
                    if p==scenes[0] and name=='horizontal':ex.setdefault(var,{})[key]=example(features,coords)
                scene_records.append(dict(scene=p.stem,axis=name,variant=var,outside_sensor_range=overflow,metrics=rec))
        print(p.stem,flush=True)
    atomic(out/'results.json',dict(protocol=sha(lock),examples=ex,rows=scene_records))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root)

