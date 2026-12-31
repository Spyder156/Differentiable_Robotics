"""Query the released official motor on original-resolution calibration images."""
import hashlib, io,json
from collections import defaultdict
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation

OUT=Path('/workspace/care_motor/foundation')
PUBLIC=Path('/workspace/fair_openpi')

def stable(tag):
    return int.from_bytes(hashlib.sha256(str(tag).encode()).digest()[:8],'little')

def history(images,states):
    q=np.asarray(states,dtype='f')
    delta=np.r_[q[-1,:3]-q[-2,:3],(Rotation.from_rotvec(q[-1,3:6])*Rotation.from_rotvec(q[-2,3:6]).inv()).as_rotvec(),
                abs(q[-1,6]-q[-1,7])-abs(q[-2,6]-q[-2,7])].astype('f')
    rgb=np.asarray([[np.asarray(Image.fromarray(view).resize((64,64),Image.Resampling.BICUBIC)) for view in pair] for pair in images])
    return rgb,np.r_[q[-1],delta].astype('f')

def fetch(con,img,wrist,state,task,seed):
    con.send(dict(img=img,wrist=wrist,state=state,task=task,seed=seed))
    plan=np.asarray(con.recv(),dtype='f')
    assert plan.shape==(10,7) and np.isfinite(plan).all()
    return plan

def main():
    OUT.mkdir(exist_ok=True);folder=OUT/'calibration';folder.mkdir(exist_ok=True)
    roster=json.loads((PUBLIC/'episodes.json').read_text());names={r['task_index']:r['task'] for r in map(json.loads,(PUBLIC/'public_tasks.jsonl').read_text().splitlines())}
    groups=defaultdict(list)
    for r in roster:groups[r['split'],r['task']].append(r['id'])
    con=Client(str(OUT/'motor.sock'),family='AF_UNIX')
    for (split,task),episodes in sorted(groups.items()):
        for eid in sorted(episodes,key=lambda x:stable(('care',x)))[:12 if split=='train' else 2]:
            out=folder/f'{split}_{task}_{eid}.npz'
            if out.exists():continue
            raw=pq.read_table(PUBLIC/'data'/f'ep{eid}.parquet',columns=['image','wrist_image','state','actions']).to_pydict()
            q=np.array(raw['state'],'f');a=np.array(raw['actions'],'f')
            def read(t):
                return [np.asarray(Image.open(io.BytesIO(raw[k][t]['bytes'])).convert('RGB')) for k in ('image','wrist_image')]
            choices=np.arange(8,len(a)-9,8)
            if not len(choices):continue
            ticks=sorted(np.random.default_rng(stable(eid)).choice(choices,min(4,len(choices)),False))
            samples=[]
            for t in ticks:
                times=[t-4,t-2,t]; images=[read(j) for j in times]; next_img=read(t+4)
                rgb,robot=history(images,q[[t-4,t-1,t]])
                plan=fetch(con,*images[-1],q[t],names[task],stable(('source',eid,t)))
                # Sensory target: actual appearance displacement over each 4×4 region plus achieved translation/rotation/jaw.
                future,_=history([next_img],q[[t,t+4]])
                diff=(future[0].astype('f')-rgb[-1]).reshape(2,4,16,4,16,3)/255.
                optical=np.sqrt((diff**2).mean((2,4,5))).ravel()
                _,disp=history([next_img],q[[t,t+4]])
                samples.append((rgb,robot,plan,a[t:t+10],np.r_[optical,disp[-7:]]))
            with out.with_suffix('.part').open('wb') as f:np.savez_compressed(f,ticks=ticks,**dict(zip(('rgb','robot','plan','actions','next_change'),map(np.array,zip(*samples)))))
            out.with_suffix('.part').replace(out)
    con.send(None);con.close();(OUT/'source.complete').touch()
if __name__=='__main__':main()
