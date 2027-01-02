"""Replay the exact training sampler to count images, labels, duplicates and coverage."""
from functools import lru_cache
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from data import dump
# Mirror the integer-composition prior without importing PyTorch for archive-only stats.
@lru_cache(None)
def compositions(length,slots):
    if slots==0:return int(length==0)
    if not slots<=length<=20*slots:return 0
    return sum(compositions(length-g,slots-1) for g in range(1,21))
@lru_cache(None)
def feasible(phase,age,rem):
    if not rem:return 0,int(60-phase+age<=20)
    return (compositions(60-phase,rem) if age<=20 else 0),sum(compositions(60-phase+age-g,rem) for g in range(age+1,21))
def audit(root,seed,steps):
    source=json.loads((root/'data.json').read_text())
    train=[r['id'] for r in source['rows'] if r['split']=='train']
    count={r['id']:r['frames'] for r in json.loads((root/'source/verified.json').read_text())['episodes']} if (root/'source/verified.json').is_file() else {}
    if not count:
        for e in train:
            with np.load(root/'data'/f'ep{e}.npz') as f:count[e]=len(f['q'])
    seen={e:np.zeros((3,count[e]),bool) for e in train}
    anchors=valid=padding=0
    rng=np.random.default_rng(17231+seed);draw=bytes(32)
    for step in range(1,max(steps)+1):
        ids=[]
        for _ in range(8):
            eid=int(rng.choice(train));n=count[eid];last=0;remaining=5;eligible=[]
            for i in range(1,60):
                yes,wait=feasible(i,i-last,remaining)
                if yes and wait and i-last<n:eligible.append((i,i-last))
                if yes and rng.random()<yes/(yes+wait):last=i;remaining-=1
            phase,age=eligible[rng.integers(len(eligible))];now=int(rng.integers(age,n));old=now-age
            ids.append([eid,old,now,phase])
            for t in (old,now):
                seen[eid][0,t]=True;seen[eid][1,max(0,t-8):t+1]=True;seen[eid][2,t:min(t+20,n)]=True
                anchors+=1;valid+=min(20,n-t);padding+=max(0,8-t)
        draw=hashlib.sha256(draw+np.asarray(ids,dtype='<i4').tobytes()).digest()
        if step in steps:
            unique=np.stack([row.sum(1) for row in seen.values()]).sum(0).tolist()
            dump(root/'parity'/f'exposures_{seed}_{step}.json',dict(seed=seed,steps=step,draw=draw.hex(),paired_openings=anchors,distinct_opening_frames=unique[0],distinct_history_frames=unique[1],distinct_command_labels=unique[2],stock_stereo_image_frames=2*anchors,mixed_stereo_image_frames=18*anchors,mixed_left_boundary_repeated_frames=padding,unmasked_supervised_command_slots=valid,ordered_target_slots=20*anchors,available_controls=source['train_frames'],source_episodes=len(train)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('seed',type=int);p.add_argument('steps',type=int,nargs='+');d=p.parse_args();audit(d.root,d.seed,d.steps)
