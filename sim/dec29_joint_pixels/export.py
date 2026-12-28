"""Stream one lossless, verified episode-window shard out of an existing pixel library."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

def export(task):
    root=Path('/workspace/aktok')
    idx={r['ep']:r for r in json.loads((root/'frames224/index.json').read_text())}
    split=json.loads((root/'multichunk/cache/manifest.json').read_text())['splits']
    pixels=np.load(root/'frames224/all_img.npy',mmap_mode='r')
    rgb=[];zs=[];qs=[];acts=[];prev=[];meta=[]
    for name,n,w in [('train',8,3),('validation',2,2),('unseen',6,3)]:
        rows=[r for r in split[name] if r['task']==task]
        rows.sort(key=lambda r:hashlib.sha256(f"joint-mini/{name}/{r['id']}".encode()).digest())
        if not rows:continue
        if name!='validation' and len(rows)<n:raise ValueError((name,task,len(rows)))
        for row in rows[:n]:
            entry=idx[row['id']]
            with np.load(root/'encoder_v1c/features_all'/row['file']) as f:
                z,q,a=f['trained'],f['state'],f['actions']
            total=len(a)
            if entry['T']!=total:raise ValueError(row)
            starts=np.rint(np.linspace(4,total-24,w+2)[1:-1]).astype(int)
            if len(np.unique(starts))!=w:raise ValueError('Short episode')
            for start in starts:
                ticks=np.arange(start-4,start+24)
                rgb.append(pixels[entry['start']+ticks]);zs.append(z[ticks]);qs.append(q[ticks]);acts.append(a[ticks[4:]])
                old=a[np.maximum(0,ticks-1)].copy();old[ticks==0]=0;prev.append(old)
                meta.append(({'train':0,'validation':1,'unseen':2}[name],task,row['id'],int(start)))
    if not meta:raise ValueError(task)
    buff=io.BytesIO();np.savez_compressed(buff,rgb=rgb,z=zs,q=qs,actions=acts,prev=prev,index=meta)
    sys.stdout.buffer.write(buff.getvalue())

if __name__=='__main__':export(int(sys.argv[1]))
