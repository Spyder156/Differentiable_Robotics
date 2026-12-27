"""Prepare raw, INERTIA and final-block inputs from the identical rendered images."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from pixel_camera import PixelCamera
from straight_runtime import VisualStream
from train import atomic,sha


class Cameras:
    def __init__(self,root):
        self.root=root;proj=root/'data/projections.npz'
        self.raw=PixelCamera(root/'dino',proj).cuda().eval()
        self.inertia=PixelCamera(root/'dino',proj).cuda().eval()
        path=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.inertia.backbone.load_state_dict(ck['backbone'])
        self.cls=nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,256)).cuda()
        self.grid=nn.Linear(768,128).cuda()
        self.cls.load_state_dict(ck['head_cls']);self.grid.load_state_dict(ck['head_grid'])
        self.a=VisualStream(None,proj,source='inertia')

    @torch.inference_mode()
    def convert(self,rgb):
        hs=[];raw=[];inertia=[]
        for chunk in np.array_split(rgb,(len(rgb)+19)//20):
            h=self.raw.prefix(chunk);hs.append(h.half().cpu());raw.append(self.raw.cells(h).half().cpu())
            h=self.inertia.prefix(chunk)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x=self.inertia.backbone.layernorm(self.inertia.backbone.encoder.layer[-1](h))
                grid=torch.nn.functional.adaptive_avg_pool2d(x[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)
                vec=torch.cat([self.cls(x[:,0]),self.grid(grid).flatten(1)],1)
            inertia.append(self.a.from_raw(vec).half().cpu())
        return tuple(torch.cat(arr).numpy() for arr in (hs,raw,inertia))


def pixel_shift(images,dx,dy):
    h,w=images.shape[1:3];pad=np.pad(images,((0,0),(1,1),(1,1),(0,0)),mode='reflect')
    return pad[:,1-dy:1-dy+h,1-dx:1-dx+w].copy()


def raw_rows(root):
    for split,prefix in [('calibration','calibration_'),('fresh','fresh_')]:
        for p in sorted((root/'assay_data'/split).glob(prefix+'*.npz')):
            with np.load(p) as f:
                arrays=[f['history'],f['hold'],f['close'],f['translate']]
                arrays.extend(pixel_shift(f['hold'],dx,dy) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)])
                yield split,p,np.concatenate(arrays),{k:f[k] for k in ['hold_q','close_q','translate_q']}
    for split in ['train','validation','test']:
        for row in json.loads((root/'sem_data/manifest.json').read_text())[split]:
            p=root/'sem_data'/row['path']
            with np.load(p) as f:
                imgs=f['rgb'];rgb=np.stack([np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC)) for x in imgs])
                yield 'mug_'+split,p,rgb,dict(labels=np.asarray(row['label']),group=row['group'],condition=row.get('condition','source'))


def run(root):
    out=root/'assay_cache';out.mkdir(exist_ok=True);cache=Path('/tmp/dec28_physical');cache.mkdir(exist_ok=True)
    model=Cameras(root);receipts={}
    for split,p,rgb,meta in raw_rows(root):
        parent=out/split;parent.mkdir(exist_ok=True);dest=parent/p.name;hidden=cache/(split+'_'+p.name)
        if not (dest.exists() and hidden.exists()):
            h,raw,inertia=model.convert(rgb)
            if split.startswith('mug_'):
                ids=[0,8,16,23,31];ema=[raw[0].astype('float32')]
                for frame in raw[1:]:ema.append(.25*frame+.75*ema[-1])
                meta['ema_dense']=np.stack(ema)[ids].astype('float16')
                h,raw,inertia=h[ids],raw[ids],inertia[ids]
            with hidden.with_suffix('.part').open('wb') as f:np.save(f,h,allow_pickle=False)
            hidden.with_suffix('.part').replace(hidden)
            tmp=dest.with_suffix('.part')
            with tmp.open('wb') as f:np.savez(f,raw=raw,inertia=inertia,**meta)
            tmp.replace(dest)
        receipts[split+'/'+p.name]=dict(source=sha(p),cache=sha(dest))
    atomic(out/'complete.json',receipts);print('prepared physical/semantic assays',len(receipts),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root)

