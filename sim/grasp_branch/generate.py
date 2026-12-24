"""Generate native branch data or execute locked choices on prospective initial states.

One process can own each shard. Rows are published only after all arrays exist.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from native import MugTask, TASK, MUG

TRIALS = 8
RANGES = {'train': range(0,30), 'validation': range(30,38), 'test': range(38,50)}


def write_json(p,obj):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,allow_nan=False))
    temp.replace(p)


def save_npz(p,**kwargs):
    with tempfile.NamedTemporaryFile(dir=str(p.parent),delete=False,suffix='.npz') as file:
        np.savez_compressed(file,**kwargs)
    Path(file.name).replace(p)


def configuration(init,rep):
    rng=np.random.RandomState(31281+init*TRIALS+rep)
    bucket=np.random.RandomState(5361+init).permutation(TRIALS)[rep]
    lo,hi=([(0,.008)]*2+[(.009,.053)]*4+[(.053,.085)]*2)[bucket]
    radius=rng.uniform(lo,hi)
    azimuth=rng.uniform(-np.pi,np.pi)
    return radius*np.array([np.cos(azimuth),np.sin(azimuth)]),int(rng.randint(1,9))


def snapshot(env,x,s,a):
    robot=env.env.robots[0]
    digest=hashlib.sha256()
    for v in (env.env.get_sim_state(),env.sim.data.qacc_warmstart,env.sim.data.ctrl,
              robot.gripper.current_action,robot.controller.goal_pos,robot.controller.goal_ori,x,s,a):
        digest.update(np.ascontiguousarray(v).tobytes())
    return x[-32:],s[-32:],a[-32:],digest.hexdigest()


def prefix(env,init,rep):
    offset,lift=configuration(init,rep)
    return snapshot(env,*env.prefix(init,offset,lift))


def read_rows(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def split_rows(folder,split):
    paths=sorted((folder/'rows'/split).glob('*.json'))
    return [json.loads(p.read_text()) for p in paths]


def manifest(folder,split):
    import fcntl
    with (folder/(split+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        rows=split_rows(folder,split)
        tmp=folder/(split+'.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        tmp.replace(folder/(split+'.jsonl'))


def branch(env,choice,xy=None,before_reacquire=None):
    env.frames=[];env.states=[];env.actions=[];env.record=True
    before=env.step_count
    success=env.finish(choice,xy,before_reacquire)
    env.record=False
    idx=np.linspace(0,len(env.frames)-1,12,dtype=int)
    frames=np.stack([env.frames[i] for i in idx])
    return bool(success),frames,env.step_count-before


def build(folder,split,shard,nshards):
    for p in ('prefixes','private','rows/'+split):
        (folder/p).mkdir(parents=True,exist_ok=True)
    env=MugTask()
    try:
        assert len(env.initial)==50
        for init in RANGES[split]:
            for rep in range(TRIALS):
                if ((init-RANGES[split].start)*TRIALS+rep)%nshards!=shard:continue
                sample=f'i{init:03d}_s{rep:02d}'
                row_file=folder/'rows'/split/(sample+'.json')
                if row_file.exists():continue
                x,s,a,digest=prefix(env,init,rep)
                relative='prefixes/'+sample+'.npz'
                save_npz(folder/relative,rgb=x,proprio=s,prev_action=a,decision_idx=np.int32(len(x)-1))
                row=dict(id=sample,group=init,init=init,seed=rep,split=split,path=relative)
                diagnostic=dict(digest=digest,held=env.held(),lift=float(env.body_pose(MUG)[0][2]-env.z0),
                                retry_xy=env.grasp_target()[:2].tolist(),plate_xy=env.plate[:2].tolist(),
                                mug_initial=env.mug0.tolist(),offset=configuration(init,rep)[0].tolist(),
                                lift_steps=configuration(init,rep)[1],task=TASK)
                write_json(folder/'private'/(sample+'.json'),diagnostic)
                if split!='test':
                    c,_,nc=branch(env,False)
                    _,_,_,replayed=prefix(env,init,rep)
                    if digest!=replayed: raise RuntimeError('Native fork mismatch: '+sample)
                    r,_,nr=branch(env,True)
                    row.update(continue_success=int(c),replan_success=int(r),continue_steps=nc,replan_steps=nr,
                               retry_xy=diagnostic['retry_xy'],verified_held=diagnostic['held'],measured_lift=diagnostic['lift'])
                write_json(row_file,row)
                manifest(folder,split)
                print(sample,split,row.get('continue_success'),row.get('replan_success'),flush=True)
    finally:
        env.env.close()


def execute(folder,choices,folder_out,shard,nshards):
    rows=read_rows(choices.read_text())
    allowed={r['id']:r for r in split_rows(folder,'test')}
    unique={}
    for row in rows:
        assert row['id'] in allowed
        choice=bool(row['replan'])
        xy=row.get('retry_xy') if choice else None
        key=(row['id'],choice,tuple(xy) if xy is not None else None)
        unique[key]=True
    folder_out.mkdir(exist_ok=True,parents=True)
    (folder_out/'frames').mkdir(exist_ok=True)
    (folder_out/'rows').mkdir(exist_ok=True)
    env=MugTask()
    try:
        for index,key in enumerate(sorted(unique,key=str)):
            if index%nshards!=shard:continue
            sample,choice,xy=key
            tag=sample+('_replan' if choice else '_continue')
            if xy is not None:tag+='_'+hashlib.sha256(np.asarray(xy,np.float64).tobytes()).hexdigest()[:12]
            row_file=folder_out/'rows'/(tag+'.json')
            if row_file.exists():continue
            r=allowed[sample]
            _,_,_,digest=prefix(env,r['init'],r['seed'])
            expected=json.loads((folder/'private'/(sample+'.json')).read_text())['digest']
            if digest!=expected:raise RuntimeError('Native replay mismatch: '+sample)
            success,frames,n=branch(env,choice,np.array(xy) if xy is not None else None)
            rel='frames/'+tag+'.npz'
            save_npz(folder_out/rel,rgb=frames)
            write_json(row_file,dict(id=sample,replan=choice,retry_xy=xy,success=success,steps=n,
                                     frames_path=rel,verified_fork=digest))
            print(tag,success,flush=True)
    finally:
        env.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch/dataset'))
    p.add_argument('--split',choices=list(RANGES),default='train')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--choices',type=Path);p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.choices:
        assert args.out is not None
        execute(args.root,args.choices,args.out,args.shard,args.shards)
    else:build(args.root,args.split,args.shard,args.shards)
