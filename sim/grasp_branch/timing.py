"""Prospective first-crossing evaluation. No branch rewards emitted during collection."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from native import MugTask
from generate import RANGES, TRIALS, branch, read_rows, save_npz, snapshot, write_json

STEPS = (1,3,5,8)


def offset_for(init,rep):
    # Independent perturbations draw from the original predeclared magnitude mixture.
    group_rng=np.random.RandomState(157541+init)
    radius_rng=np.random.RandomState(819041+init*TRIALS+rep)
    bucket=group_rng.permutation(TRIALS)[rep]
    lo,hi=([(0,.008)]*2+[(.009,.053)]*4+[(.053,.085)]*2)[bucket]
    radius=radius_rng.uniform(lo,hi)
    azimuth=radius_rng.uniform(-np.pi,np.pi)
    return radius*np.array([np.cos(azimuth),np.sin(azimuth)])


def history(env):
    return snapshot(env,np.asarray(env.frames,dtype='uint8'),np.asarray(env.states),
                    np.asarray(env.actions,dtype='float32'))


def start(env,init,rep):
    env.prefix(init,offset_for(init,rep),lift_steps=0)
    env.record=True


def advance(env):
    env.move(env.nominal+[0,0,.10],1,1)


def collection(folder,split,shard,nshards):
    for sub in ['prefixes','records/'+split,'private']:(folder/sub).mkdir(parents=True,exist_ok=True)
    env=MugTask()
    try:
        for init in RANGES[split]:
            for rep in range(TRIALS):
                if ((init-RANGES[split].start)*TRIALS+rep)%nshards!=shard:continue
                trial=f'f{init:03d}_s{rep:02d}'
                rowfile=folder/'records'/split/(trial+'.json')
                if rowfile.exists():continue
                start(env,init,rep)
                rows=[];hashes={}
                for t in range(1,max(STEPS)+1):
                    advance(env)
                    if t not in STEPS:continue
                    sample=f'{trial}_t{t:02d}'
                    rgb,proprio,prev_action,digest=history(env)
                    rel='prefixes/'+sample+'.npz'
                    save_npz(folder/rel,rgb=rgb,proprio=proprio,prev_action=prev_action,decision_idx=np.int32(len(rgb)-1))
                    rows.append(dict(id=sample,trial_id=trial,group=init,init=init,seed=rep,
                                     lift_step=t,split=split,path=rel))
                    hashes[str(t)]=digest
                write_json(folder/'private'/(trial+'.json'),hashes)
                write_json(rowfile,rows)
                with (folder/(split+'.lock')).open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    tmp=folder/(split+'.tmp')
                    with tmp.open('w') as out:
                        for f in sorted((folder/'records'/split).glob('*.json')):
                            for row in json.loads(f.read_text()):out.write(json.dumps(row)+'\n')
                    tmp.replace(folder/(split+'.jsonl'))
                print(trial,flush=True)
    finally:env.env.close()


def execute(folder,choices,folder_out,shard,nshards):
    available={r['trial_id']:r for r in read_rows((folder/'test.jsonl').read_text())}
    options=set()
    for r in read_rows(choices.read_text()):
        assert r['trial_id'] in available
        t=int(r['lift_step'])
        assert t in (0,*STEPS)
        if 'replan' in r:assert bool(r['replan'])==(t!=0)
        options.add((r['trial_id'],t))
    (folder_out/'rows').mkdir(parents=True,exist_ok=True);(folder_out/'frames').mkdir(exist_ok=True)
    env=MugTask()
    try:
        for i,(sample,scheduled) in enumerate(sorted(options)):
            if i%nshards!=shard:continue
            tag=f'{sample}_t{scheduled:02d}';rowfile=folder_out/'rows'/(tag+'.json')
            if rowfile.exists():continue
            base=available[sample]
            start(env,base['init'],base['seed'])
            actual=scheduled or max(STEPS)
            for _ in range(actual):advance(env)
            digest=history(env)[-1]
            expected=json.loads((folder/'private'/(sample+'.json')).read_text())[str(actual)]
            if digest!=expected:raise ValueError('Counterfactual start diverged at '+tag)
            env.record=False
            success,frames,steps=branch(env,scheduled>0)
            rel='frames/'+tag+'.npz';save_npz(folder_out/rel,rgb=frames)
            write_json(rowfile,dict(trial_id=sample,lift_step=scheduled,replan=scheduled>0,success=success,
                                    steps=steps,steps_from_closure=actual+steps,frames_path=rel,verified_fork=digest))
            print(tag,success,flush=True)
    finally:env.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch/timing'))
    p.add_argument('--split',choices=('validation','test'));p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--choices',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.choices:execute(args.root,args.choices,args.out,args.shard,args.shards)
    else:collection(args.root,args.split,args.shard,args.shards)
