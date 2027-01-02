"""Lossless archive of original demonstration image bytes, random-access frame indices."""
from pathlib import Path
import json,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import io
R=Path('/workspace/standard_act')
def file(row):
    ep=row['id'];p=R/'data'/f'{ep}.npz';blob=R/'data'/f'{ep}.bin'
    if p.exists() and blob.exists():return
    t=pq.read_table(R/'source/parquet'/f'{ep:06}.parquet',columns=['image','wrist_image','state','actions']).to_pydict()
    offsets=[0]
    with blob.with_suffix('.part').open('wb') as f:
        for a,b in zip(t['image'],t['wrist_image']):
            for x in (a,b):z=x['bytes'];f.write(z);offsets.append(offsets[-1]+len(z))
    blob.with_suffix('.part').replace(blob)
    with p.with_suffix('.tmp').open('wb') as f:np.savez(f,q=np.asarray(t['state'],'f'),a=np.asarray(t['actions'],'f'),ix=np.asarray(offsets,'i8'))
    p.with_suffix('.tmp').replace(p)
def main():
    rows=json.loads((R/'source/episodes.json').read_text());(R/'data').mkdir(exist_ok=True)
    assert len(rows)==960 and sum(x['split']=='train' for x in rows)==800
    with ThreadPoolExecutor(6) as ex:
        for j,_ in enumerate(ex.map(file,rows)):
            if j%100==0:print(j,flush=True)
    q=[];a=[]
    for row in rows:
        if row['split']=='train':
            with np.load(R/'data'/f"{row['id']}.npz") as v:q.append(v['q']);a.append(v['a'])
    q=np.concatenate(q);a=np.concatenate(a)
    goals={d['task']:d['task_index'] for d in map(json.loads,(R/'source/meta/tasks.jsonl').read_text().splitlines())}
    (R/'stats.json').write_text(json.dumps(dict(qm=q.mean(0).tolist(),qs=q.std(0).clip(.001).tolist(),am=a.mean(0).tolist(),astd=a.std(0).clip(.001).tolist(),train_controls=len(q),goals=goals)))
    (R/'data.ready').touch()
if __name__=='__main__':main()
