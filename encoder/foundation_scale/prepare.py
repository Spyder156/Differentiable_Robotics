"""Build nested source panels and a genuinely separate target-window split."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pyarrow.parquet as pq


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(values):
    sizes=np.asarray([len(x) for x in values],dtype=np.int32)
    return np.frombuffer(b''.join(values),np.uint8),np.r_[0,np.cumsum(sizes)]


def candidates(cache,rows,exclude,per_task,rng):
    eligible=[r for r in rows if r['id'] not in exclude]
    f=defaultdict(list)
    for r in eligible:f[r['task']].append(r)
    selected=[]
    for task,entries in sorted(f.items()):
        pools=[]
        for j in rng.permutation(len(entries)):
            r=entries[j];path=cache/'episodes'/r['file']
            with np.load(path) as ep:n=len(ep['a'])
            steps=np.arange(16,n-15,16);rng.shuffle(steps)
            if len(steps):pools.append((r,list(map(int,steps))))
        chosen=[]
        while len(chosen)<per_task:
            before=len(chosen)
            for r,steps in pools:
                if steps:chosen.append((r,steps.pop()))
                if len(chosen)==per_task:break
            if len(chosen)==before:raise ValueError('Insufficient fresh grid-aligned windows')
        for rank,(r,origin) in enumerate(chosen):
            selected.append(dict(row=r,origin=origin,rank=rank,task=task))
    return selected


def prepare(project,donor,out):
    out.mkdir(exist_ok=True,parents=True);folder=out/'windows';folder.mkdir(exist_ok=True)
    initial=json.loads((donor/'protocol.json').read_text())
    cache=project/'multichunk/cache';meta=json.loads((cache/'manifest.json').read_text())['splits']
    texts=json.loads((project/'tasks.json').read_text());lookup={p.stem:p for p in (project/'data/libero_full/data').rglob('*.parquet')}
    plan=[]
    for row in initial['windows']:
        if row['split']=='test':continue
        src=donor/'windows'/(row['name']+'.npz');dest=folder/src.name
        if not dest.exists():shutil.copyfile(src,dest)
        if sha(dest)!=row['sha256']:raise ValueError('Original window differs')
        plan.append(dict(**row,level=1))
    todo=[]
    for split,subset,count,seed in [('train','train',56,11081225),('test','unseen',20,11201225)]:
        used={r['episode'] for r in initial['windows'] if r['split']==split}
        for item in candidates(cache,meta[subset],used,count,np.random.default_rng(seed)):
            todo.append(dict(**item,split=split,level=(4 if item['rank']<24 else 8) if split=='train' else 0))
    by_episode=defaultdict(list)
    for item in todo:by_episode[item['row']['id']].append(item)
    for count,(eid,items) in enumerate(sorted(by_episode.items())):
        r=items[0]['row'];file=cache/'episodes'/r['file']
        video=pq.read_table(lookup[file.stem],columns=['image','wrist_image','state','actions','episode_index','task_index'])
        with np.load(file) as ep:
            z,q,a=ep['z'],ep['q'],ep['a']
            if video.num_rows!=len(a) or video['episode_index'][0].as_py()!=eid or video['task_index'][0].as_py()!=r['task']:raise ValueError('Episode mismatch')
            for item in items:
                t=item['origin'];partition=item['split'];task=r['task'];name=f'scale_{partition}_t{task:02d}_e{eid:04d}_f{t:04d}'
                p=folder/(name+'.npz');query=initial['query_offsets']
                if not p.exists():
                    v=[]
                    for col in ('image','wrist_image'):v.extend(pack([video[col][t+d].as_py()['bytes'] for d in query]))
                    for d in query:
                        if not np.allclose(q[t+d],video['state'][t+d].as_py(),rtol=0,atol=1e-6) or not np.allclose(a[t+d],video['actions'][t+d].as_py(),rtol=0,atol=1e-6):raise ValueError('Camera/control mismatch')
                    np.savez_compressed(p,front=v[0],front_offsets=v[1],wrist=v[2],wrist_offsets=v[3],z=z[t-15:t+16],
                        q=q[t-15:t+16],prev=a[t-16:t+15],action=a[t:t+16],task=texts[str(task)],task_id=task,origin=t)
                plan.append(dict(name=name,split=partition,task=task,episode=eid,frame=t,sha256=sha(p),level=item['level']))
        if count%100==0:print('episodes packed',count,flush=True)
    counts=[sum(r['split']=='train' and r['level']<=s for r in plan) for s in (1,4,8)]
    if counts!=[240,960,1920] or sum(r['split']=='test' for r in plan)!=200:raise ValueError(counts)
    spec=dict(initial,windows=plan,source_sizes=counts,seed=[11,22,33],target=200,
        donor_sha=sha(donor/'protocol.json'),design_sha=sha(out/'code/README.md'),training='Nested data scales and separate equal-update and proportional-exposure schedules.')
    encoded=json.dumps(spec,sort_keys=True);target=out/'protocol.json'
    if target.exists() and target.read_text()!=encoded:raise ValueError('Scaling data changed')
    target.write_text(encoded);print(counts,len(plan),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('donor',type=Path);p.add_argument('out',type=Path);a=p.parse_args();prepare(a.project,a.donor,a.out)
