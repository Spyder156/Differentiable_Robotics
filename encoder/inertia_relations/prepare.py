"""Seal source splits and record translated RGB pairs using a frozen DINOv2 encoder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2Model

DATA=Path('/workspace/aktok')


def protocol(root):
    manifest=DATA/'multichunk/cache/manifest.json';split=json.loads(manifest.read_text())['splits']
    spec=dict(manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),train=[r['id'] for r in split['train']],validation=[r['id'] for r in split['validation']],test_task_ids=list(range(10)),
              variants=['relation','no_relation'],seeds=[11,22,33],steps=1200,batch=10,short_window=12,separated_frames=8,translated_train_views_per_episode=6,
              encoder='Frame-local spatial transformer and residual over frozen DINOv2-base CLS and 4x4 mean-pooled patch tokens. Output 256+16x128. The DINO backbone is frozen.',
              primary_encoders=['raw_dino','ema_dino','pca_anchor','inertia_v1c','no_relation','relation'],selection='Fixed budget for all seeds. Fit every encoder and calibration/probe parameter from source train or validation; evaluate held-out task demos only after all six encoders freeze.',
              metrics=['within-episode centered participation ratio and top3 mass','full-dimensional turn at nonstationary frames','1px/2px displacement relative to natural frame displacement','train-only paired color classifier with untouched 48-case test','same-capacity causal action readout on 379 task-held-out demos'])
    return split,spec


def translated(image,dx,dy):
    h,w=image.shape[:2];pad=3
    x=np.pad(image,((pad,pad),(pad,pad),(0,0)),mode='reflect')
    return x[pad-dy:pad-dy+h,pad-dx:pad-dx+w]


@torch.inference_mode()
def encode(model,images):
    x=torch.from_numpy(np.ascontiguousarray(images)).cuda().permute(0,3,1,2).float()/255
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',dtype=torch.bfloat16):h=model(pixel_values=x).last_hidden_state.float()
    g=F.adaptive_avg_pool2d(h[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).flatten(1)
    return torch.cat([h[:,0],g],-1).half().cpu().numpy()


def main(root,split_name):
    root.mkdir(parents=True,exist_ok=True);split,spec=protocol(root);dest=root/'protocol.json'
    if dest.exists() and json.loads(dest.read_text())!=spec:raise ValueError('Existing study protocol differs')
    if not dest.exists():dest.write_text(json.dumps(spec,indent=2))
    if split_name!='train' and not (root/'freeze.json').exists():raise ValueError('Freeze all encoders before task-held-out screens')
    folder=root/'jitter'/split_name;folder.mkdir(parents=True,exist_ok=True);raw=np.load(DATA/'frames224/all_img.npy',mmap_mode='r');index={r['ep']:(r['start'],r['T']) for r in json.loads((DATA/'frames224/index.json').read_text())}
    model=Dinov2Model.from_pretrained('facebook/dinov2-base',local_files_only=True).cuda().eval();old=None
    if split_name!='train':
        from grasp_state import Features
        old=Features(DATA/'encoder_v1c/encoder_v1c_step6000.pt').cuda().eval()
    directions=[(u,v) for u in (-1,0,1) for v in (-1,0,1) if (u,v)!=(0,0)]
    for j,row in enumerate(split[split_name]):
        out=folder/row['file']
        if out.exists():continue
        eid=row['id'];st,n=index[eid];rng=np.random.default_rng(311133+eid)
        idx=np.array(sorted(rng.choice(n,6,replace=False)));images=np.stack([raw[st+t] for t in idx]);shifts=np.array([np.array(directions[rng.integers(len(directions))])*(1+k%2) for k in range(6)])
        shifted=np.stack([translated(img,*xy) for img,xy in zip(images,shifts)]);vectors=encode(model,np.concatenate([images,shifted]));tmp=out.with_suffix('.part')
        extra={}
        if old is not None:
            pixels=torch.from_numpy(np.concatenate([images,shifted])).cuda().permute(0,3,1,2).float()/255
            pixels=(pixels-pixels.new_tensor([.485,.456,.406])[None,:,None,None])/pixels.new_tensor([.229,.224,.225])[None,:,None,None]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):iv=old(pixels).half().cpu().numpy()
            extra={'inertia_clean':iv[:6],'inertia_translated':iv[6:]}
        with tmp.open('wb') as f:np.savez(f,t=idx,xy=shifts,clean=vectors[:6],translated=vectors[6:],**extra)
        tmp.replace(out)
        if j%150==0:print('recorded',split_name,j+1,len(split[split_name]),flush=True)
    (folder/'complete.json').write_text(json.dumps(dict(episodes=len(split[split_name]),augmentation='RGB reflected by deterministic 1 or 2 pixel offsets; DINO extraction on original and shifted pixels.')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--split',choices=['train','validation','unseen'],default='train');a=p.parse_args();main(a.root,a.split)
