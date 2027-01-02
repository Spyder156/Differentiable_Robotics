"""Decode the exact pilot's public episodes and fit normalization on source only."""
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(f'.{os.getpid()}.part');tmp.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False));tmp.replace(p)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def prepare(source,root):
    import pyarrow.parquet as pq
    rs=json.loads((source/'episodes.json').read_text())
    assert sha(source/'episodes.json')=='fb62184eaf98a88bbb4c565ed7b9e251c0dcd4d9d29daa2efc20a77729aac9ea'
    dest=root/'data';dest.mkdir(exist_ok=True,parents=True)
    def decode(r):
        eid,task=int(r['id']),int(r['task'])
        p=source/'parquet'/f'{eid:06d}.parquet';out=dest/f'ep{eid}.npz'
        if not out.exists():
            tab=pq.read_table(p,columns=['episode_index','task_index','frame_index','image','wrist_image','state','actions'],use_threads=False).to_pydict()
            n=len(tab['state']);assert set(tab['episode_index'])=={eid} and set(tab['task_index'])=={task} and tab['frame_index']==list(range(n))
            rgb=np.empty((n,2,64,64,3),'u1')
            for cam,key in enumerate(('image','wrist_image')):
                for i,x in enumerate(tab[key]):
                    with Image.open(io.BytesIO(x['bytes'])) as im:rgb[i,cam]=np.asarray(im.convert('RGB').resize((64,64),Image.Resampling.BICUBIC))
            with out.with_suffix('.part').open('wb') as f:np.savez(f,rgb=rgb,q=np.asarray(tab['state'],'f'),a=np.asarray(tab['actions'],'f'))
            out.with_suffix('.part').replace(out)
        return {'id':eid,'task':task,'split':r['split'],'sha':sha(out),'source_sha':sha(p)}
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(decode,rs))
    count=0;sums={k:np.zeros(sz,'d') for k,sz in [('q',8),('a',7),('rgb',(2,3))]};squares={k:v.copy() for k,v in sums.items()}
    for r in rows:
        if r['split']!='train':continue
        with np.load(dest/f"ep{r['id']}.npz") as d:
            count+=len(d['q'])
            for k in ('q','a'):
                x=d[k].astype('d');sums[k]+=x.sum(0);squares[k]+=(x*x).sum(0)
            for im in np.array_split(d['rgb'],max(1,len(d['q'])//16)):
                x=im.astype('d')/255;sums['rgb']+=x.sum((0,2,3))/4096;squares['rgb']+=(x*x).sum((0,2,3))/4096
    stats={}
    for k in sums:
        m=sums[k]/count;sd=np.maximum(squares[k]/count-m*m,1e-6)**.5;stats[k]=[m.tolist(),sd.tolist()]
    goals={d['task']:d['task_index'] for d in map(json.loads,(source/'meta/tasks.jsonl').read_text().splitlines())}
    dump(root/'data.json',dict(rows=rows,goals=goals,stats=stats,train_frames=count,roster_sha=sha(source/'episodes.json')))

if __name__=='__main__':
    import sys
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
