"""Decode exact causal exterior RGB and align state/action histories to the sealed teacher."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(project,scale,out):
    out.mkdir(exist_ok=True,parents=True);spec=json.loads((scale/'protocol.json').read_text());rows=spec['windows']
    if (out/'data.json').is_file():return
    index={p.stem:p for p in (project/'data/libero_full/data').rglob('*.parquet')}
    episodes=defaultdict(list)
    for i,r in enumerate(rows):episodes[r['episode']].append((i,r))
    pixels=np.lib.format.open_memmap(out/'rgb.npy',mode='w+',dtype='uint8',shape=(len(rows),25,64,64,3))
    z=np.empty((len(rows),25,256),'f2');q=np.empty((len(rows),25,8),'f4');prev=np.empty((len(rows),25,7),'f4');act=np.empty((len(rows),25,7),'f4')
    checked=0
    for j,(eid,entries) in enumerate(sorted(episodes.items())):
        key=f'episode_{eid:06d}';video=pq.read_table(index[key],columns=['image','episode_index','task_index'],use_threads=False)
        if int(video['episode_index'][0].as_py())!=eid:raise ValueError(eid)
        with np.load(project/'multichunk/cache/episodes'/(key+'.npz')) as cache:
            za,qa,aa=cache['z'],cache['q'],cache['a']
        frames={}
        for i,r in entries:
            t=r['frame'];ids=np.arange(t-15,t+10)
            for k in ids:
                if k not in frames:
                    frame=video['image'][int(k)].as_py()['bytes'];frames[k]=np.asarray(Image.open(io.BytesIO(frame)).convert('RGB').resize((64,64),Image.Resampling.BILINEAR))
            pixels[i]=np.stack([frames[k] for k in ids])
            front=video['image'][t].as_py()['bytes']
            with np.load(scale/'windows'/(r['name']+'.npz')) as w:
                if not(np.array_equal(np.frombuffer(front,np.uint8),w['front'][:int(w['front_offsets'][1])]) and np.array_equal(w['q'][:25],qa[ids]) and np.array_equal(w['prev'][:25],aa[ids-1]) and np.array_equal(w['z'][:25],za[ids])):raise ValueError(('Native prefix mismatch',r['name']))
                z[i]=w['z'][:25];q[i]=w['q'][:25];prev[i]=w['prev'][:25];act[i]=aa[ids]
            checked+=1
        if j%100==0:print('episodes',j,'windows',checked,flush=True)
    pixels.flush();np.savez(out/'histories.npz',z=z,q=q,prev=prev,action=act)
    (out/'data.json').write_text(json.dumps(dict(protocol_sha256=digest(scale/'protocol.json'),windows=len(rows),exact_checks=checked,frames=25,
        rgb_sha256=digest(out/'rgb.npy'),history_sha256=digest(out/'histories.npz'),ordering=[r['name'] for r in rows]),indent=2))
    print('data complete',checked,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('scale',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.project,a.scale,a.out)
