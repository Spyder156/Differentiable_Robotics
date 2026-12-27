"""Controlled precision switches for each stage of the original v1c camera."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from assay_features import Cameras
from train import atomic,sha


def grid(z):
    return F.adaptive_avg_pool2d(z[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)


class PrecisionCamera:
    def __init__(self,root):
        self.cam=Cameras(root)
        self.p=self.cam.a.p
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def inputs(self,x):
        return (x.permute(0,3,1,2).float()/255-self.mean)/self.sd
    def head(self,z,bf):
        z=z.float()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf):
            return torch.cat([self.cam.cls(z[:,0]),self.cam.grid(grid(z)).flatten(1)],1).float()
    def project(self,v):
        scene=(v[:,:256]-self.p['mu2'])@self.p['basis2'];g=(v[:,256:].reshape(-1,16,128)-self.p['mu3'])@self.p['basis3']
        return torch.cat([scene[:,None],g],1).reshape(len(v),-1)
    def trunk(self,x,bf):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf):
            return self.cam.inertia.backbone(pixel_values=x).last_hidden_state
    @torch.inference_mode()
    def all(self,x):
        z=self.inputs(x)
        y=self.trunk(z,False);full=self.head(y,False);head=self.head(y,True)
        b=self.trunk(z,True);bf=self.head(b,True);trunk=self.head(b,False)
        out=dict(native32=full,nativebf=bf,headbf=head,backbonebf=trunk,storagebf=full.bfloat16().float(),storage16=full.half().float(),
                 white32=self.project(full).half().float(),whitebf=self.project(bf).half().float())
        for bfcomp,name in [(False,'dino32'),(True,'dinobf')]:
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bfcomp):
                r=self.cam.raw.backbone(pixel_values=z).last_hidden_state
            # Same 544 native-scaled retained dimensions across both DINO controls.
            p=self.cam.raw
            c=(r[:,0].float()-p.mu0)@p.basis0;g=(grid(r).float()-p.mu1)@p.basis1
            c=c/torch.linalg.vector_norm(p.basis0,dim=0);g=g/torch.linalg.vector_norm(p.basis1,dim=0)
            out[name]=torch.cat([c[:,None],g],1).flatten(1)
        return out


def rows(root,fresh):
    if fresh:
        return [(r,root/'precision_physical/scenes'/(r['key']+'.npz')) for r in json.loads((root/'precision_physical/protocol.json').read_text())['rows']]
    return [(r,root/'counterfactual/scenes'/(r['key']+'.npz')) for r in json.loads((root/'counterfactual/protocol.json').read_text())['rows'] if r['split'] in ('train','validation')]


@torch.inference_mode()
def export(root,fresh):
    folder=root/'precision_physical';out=folder/'features';out.mkdir(exist_ok=True,parents=True);cam=PrecisionCamera(root)
    for fresh_part in ([False,True] if fresh else [False]):
        if fresh_part:
            while not (folder/'native_capture.json').exists():time.sleep(8)
        records={}
        for row,path in rows(root,fresh_part):
            ck=out/(row['key']+'.npz')
            if not ck.is_file():
                with np.load(path) as data:
                    rgb=data['rgb'];images=np.concatenate([data['history'],rgb.reshape(-1,224,224,3)])
                pieces={}
                # Group many same-size observations when extracting; a dedicated singleton
                # parity and latency run records precision-specific batch effects separately.
                for frames in np.array_split(images,(len(images)+11)//12):
                    for label,v in cam.all(torch.from_numpy(frames).cuda()).items():
                        pieces.setdefault(label,[]).append(v.cpu().numpy())
                with ck.with_suffix('.part').open('wb') as sink:
                    np.savez(sink,**{key:np.concatenate(v) for key,v in pieces.items()})
                ck.with_suffix('.part').replace(ck)
            records[ck.name]=sha(ck)
        atomic(folder/('features_fresh.json' if fresh_part else 'features_source.json'),dict(files=records,code=sha(Path(__file__))))
        print('encoded',len(records),'fresh',fresh_part,flush=True)


@torch.inference_mode()
def speed(root):
    folder=root/'precision_physical';cam=PrecisionCamera(root)
    with np.load(rows(root,False)[0][1]) as d:x=torch.from_numpy(d['history']).cuda()
    rng=np.random.default_rng(2941);out={}
    variants={'native32':(False,False),'nativebf':(True,True),'headbf':(False,True),'backbonebf':(True,False)}
    def forward(im,mode):
        bf,head=variants[mode];return cam.head(cam.trunk(cam.inputs(im),bf),head)
    for k in variants:
        for _ in range(5):forward(x[:1],k)
    torch.cuda.synchronize()
    measurements={k:[] for k in variants}
    for i in range(60):
        for k in rng.permutation(list(variants)):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();forward(x[i%4:i%4+1],k);b.record();b.synchronize();measurements[k].append(a.elapsed_time(b))
    for k,s in measurements.items():
        one=torch.cat([forward(x[j:j+1],k) for j in range(4)]);batch=forward(x,k)
        out[k]=dict(median_gpu_ms=float(np.median(s)),p90_ms=float(np.percentile(s,90)),
            singleton_vs_batch_relative_rms=float(torch.linalg.norm(one-batch)/torch.linalg.norm(one)),samples=s)
    atomic(folder/'latency.json',dict(device=torch.cuda.get_device_name(),input='1x224x224 RGB already on device through normalized original v1c output. CUDA events, 60 interleaved trials after five warm-ups; image preprocessing included, outside camera transport excluded.',results=out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--fresh',action='store_true');p.add_argument('--latency',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.latency:speed(a.root)
    else:export(a.root,a.fresh)

