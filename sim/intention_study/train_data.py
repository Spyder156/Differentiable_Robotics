"""Acquire public episodes or make 56-pixel camera features using the immutable parent."""
import concurrent.futures as cf
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

R=Path('/workspace/intention_study'); INPUT=R/'inputs'; DATA=R/'original'; FEATURES=R/'features'

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def record(path,values):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(values,indent=2));tmp.replace(path)

def roster():
    d=json.loads((INPUT/'design.json').read_text())['splits']
    rows=[dict(r,split=k) for k in ('train','validation') for r in d[k]]
    assert len(rows)==1314 and len({r['id'] for r in rows})==1314
    assert set(r['task'] for r in rows)==set(range(10,40))
    return rows

def acquire_one(row):
    import pyarrow.parquet as pq
    from public_acquire import fetch
    eid=row['id'];dest=DATA/f'ep{eid}.npz'
    if dest.exists():return
    parquet=DATA/f'ep{eid}.parquet';rel=f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'
    fetch(rel,parquet)
    tab=pq.read_table(parquet,columns=['frame_index','episode_index','task_index','image','wrist_image','state','actions'],use_threads=False).to_pydict()
    n=len(tab['state'])
    assert tab['frame_index']==list(range(n)) and set(tab['episode_index'])=={eid} and set(tab['task_index'])=={row['task']}
    rgb=np.empty((n,2,56,56,3),'u1')
    for v,key in enumerate(('image','wrist_image')):
        for i,obj in enumerate(tab[key]):
            with Image.open(io.BytesIO(obj['bytes'])) as im:rgb[i,v]=np.asarray(im.convert('RGB').resize((56,56),Image.Resampling.BICUBIC))
    with dest.with_suffix('.part').open('wb') as f:np.savez(f,rgb=rgb,q=np.asarray(tab['state'],'f'),a=np.asarray(tab['actions'],'f'))
    dest.with_suffix('.part').replace(dest)
    parquet.unlink()

def acquire():
    DATA.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        for k,_ in enumerate(ex.map(acquire_one,roster()),1):
            if k%100==0:print('public downloads',k,flush=True)
    record(R/'raw.ready.json',dict(episodes=1314,public_revision='a4336d589d589045d1c56423ffdf3b88a0e19b1f'))

@torch.inference_mode()
def extract():
    from pixel_actor import PixelActor
    FEATURES.mkdir(exist_ok=True);torch.set_num_threads(1)
    m=PixelActor('fixed').cuda().eval();ck=INPUT/'fixed_11_9600.pt'
    m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['state'])
    with np.load(INPUT/'text_clip.npz') as z:
        text=torch.tensor(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f'),device='cuda')
    rows=roster()
    for j,r in enumerate(rows):
        p=FEATURES/f"ep{r['id']}.npz"
        if p.exists():continue
        with np.load(DATA/p.name) as z:rgb=torch.as_tensor(z['rgb'],device='cuda');q=torch.as_tensor(z['q'],device='cuda');a=torch.as_tensor(z['a'],device='cuda')
        prev=torch.cat((torch.zeros_like(a[:1]),a[:-1]));lang=text[r['task']:r['task']+1]
        # Same-time one-pixel horizontal nuisance, edge replication, both views.
        hh=[]
        for pixels in (rgb,torch.cat((rgb[:,:,:,:1],rgb[:,:,:,:-1]),3)):
            fs=[];ws=[]
            for chunk in pixels.split(96):
                f,w=m.frame_tokens(chunk[:,0],chunk[:,1]);fs.append(f);ws.append(w)
            h=m.encode_tokens(torch.cat(fs)[None],torch.cat(ws)[None],q[None],prev[None],lang)[0]
            hh.append(h.cpu().numpy())
        with p.with_suffix('.part').open('wb') as f:np.savez(f,h=hh[0],shift=hh[1],a=a.cpu().numpy(),q=q.cpu().numpy(),prev=prev.cpu().numpy(),task=r['task'],episode=r['id'])
        p.with_suffix('.part').replace(p)
        if j%150==0:print('observed encodings',j,flush=True)
    record(R/'features.ready.json',dict(parent=digest(ck),source=digest(INPUT/'design.json'),files={r['id']:digest(FEATURES/f"ep{r['id']}.npz") for r in rows}))

if __name__=='__main__':
    {'acquire':acquire,'features':extract}[sys.argv[1]]()
