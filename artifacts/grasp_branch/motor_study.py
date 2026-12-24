"""Select the continuous motor controller on native validation, then deploy locked gates on fresh forks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import itertools
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from evaluate import cluster_interval,digest,indexed,read_rows,write_json

ROOT=Path('/workspace/aktok/grasp_branch')
MOTOR=ROOT/'identity/motor'
NAMES=('affine','neural')


def launch(job):
    stage,split,condition,shard,num,extras=job
    cmd=['/workspace/sim/venv/bin/python','-u',str(ROOT/'evaluation_code/motor_native.py'),'identity',stage,
         '--split',split,'--shard',str(shard),'--shards',str(num),*map(str,extras)]
    environ={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONPATH':str(ROOT/'code')}
    with (MOTOR/'logs'/f'{condition}-{shard}.log').open('w') as log:
        subprocess.run(cmd,cwd=ROOT,env=environ,stdout=log,stderr=subprocess.STDOUT,check=True)


def restore_jobs(split,condition,nshards,dest,targets,model=None,fresh=False):
    extras=['--out',dest,'--targets',targets]
    if model:extras+=['--model-code',ROOT/'policy_code','--checkpoint',model]
    else:extras+=['--scripted']
    if split=='validation':extras+=['--reps','0']
    if fresh:extras+=['--private',MOTOR/'fresh/private','--reps','4','5','6','7']
    return [('replay',split,condition,i,nshards,extras) for i in range(nshards)]


def wait(files):
    while not all(p.is_file() for p in files):time.sleep(3)


def forks(dest,count):
    table={p.stem:json.loads(p.read_text()) for p in dest.glob('*.json')}
    if len(table)!=count:raise ValueError(f'Expected {count} completed physical scenes at {dest}')
    for key,row in table.items():
        if row['prefix']!=key or row['states_verified']!=3 or len(row['verified_fork'])!=64:raise ValueError('Invalid fork')
        if np.shape(row['success'])!=(3,2):raise ValueError('Incomplete goal outcomes')
    return table


def validation():
    candidates={n:MOTOR/'models'/(n+'.npz') for n in NAMES}
    wait([*candidates.values(),MOTOR/'validation_targets.json'])
    jobs=[j for n,p in candidates.items() for j in restore_jobs('validation','validation-'+n,2,MOTOR/'validation'/n,MOTOR/'validation_targets.json',p)]
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(launch,jobs))
    scores={}
    for n in NAMES:
        v=forks(MOTOR/'validation'/n,8)
        scores[n]=sum(int(any(r['success'][0]))+int(r['success'][1][0])+int(r['success'][2][1]) for r in v.values())
    selected=max(NAMES,key=lambda n:scores[n])
    return candidates[selected],scores


def gate_bank(rows,fresh):
    ids=[r['id'] for r in rows]
    adj={}
    if fresh:
        gate_files= {k:MOTOR/'fresh/decisions'/(k+'_b50.jsonl') for k in ('relation_geometry_both','pixel_geometry_joint')}
    else:
        root=ROOT/'identity'
        gate_files={n:root/'decisions'/(n+'_b50.jsonl') for n in ('relation_geometry_both','relation_value_both','relation_detached_both','none_value_proprio')}
        gate_files['pixel_geometry_joint']=root/'pixel_to_turn/pixel_geometry_joint_b50.jsonl'
        gate_files['pixel_ranked_joint']=root/'pixel_to_turn/pixel_ranked_joint_b50.jsonl'
    wait(gate_files.values())
    for n,f in gate_files.items():
        rows_by_id=indexed(read_rows(f))
        if set(rows_by_id)!=set(ids):raise ValueError('Gate predictions do not match trial set')
        adj[n]=[bool(rows_by_id[i]['replan']) for i in ids]
    # Every second physical prefix receives a refresh, independent of the instructed color.
    bases=sorted({i.rsplit('_',1)[0] for i in ids})
    cadence=set(bases[::2])
    adj['fixed_alternating']=[i.rsplit('_',1)[0] in cadence for i in ids]
    adj['continue']=[False]*len(ids);adj['fixed_lift5_retry']=[True]*len(ids)
    return dict(ids=ids,policies=adj,threshold_inputs={str(k):digest(v) for k,v in gate_files.items()})


def run():
    motor,validation_scores=validation()
    wait([MOTOR/'fresh/test.jsonl',MOTOR/'fresh/targets.json'])
    sources=[(False,ROOT/'identity/test.jsonl',ROOT/'identity/seal.json'),(True,MOTOR/'fresh/test.jsonl',MOTOR/'fresh/targets.json')]
    cohorts={};jobs=[]
    for fresh,manifest,targets in sources:
        label='fresh' if fresh else 'original'
        cohorts[label]=gate_bank(read_rows(manifest),fresh)
        cohorts[label]['targets_sha256']=digest(targets)
        jobs+=restore_jobs('test',label+'-motor',3,MOTOR/label/'learned',targets,motor,fresh)
        if fresh:jobs+=restore_jobs('test','fresh-script',3,MOTOR/'fresh/scripted',targets,None,True)
    lock=MOTOR/'motor_lock.json'
    if lock.exists():raise ValueError('Refusing to replace a sealed motor study')
    write_json(lock,dict(timestamp=datetime.now(timezone.utc).isoformat(),model=str(motor.relative_to(ROOT)),model_sha256=digest(motor),
                         validation_successes=validation_scores,validation_branches=24,selection='most native successes on 24 validation branches, tie to affine',
                         initial_groups=list(range(38,50)),cohorts=cohorts))
    print('sealed learned motor',motor,validation_scores,flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(launch,jobs))
    analyze()


def analyze():
    lock=json.loads((MOTOR/'motor_lock.json').read_text())
    if digest(ROOT/lock['model'])!=lock['model_sha256']:raise ValueError('Learned actor changed after validation')
    report={}
    for label,cohort in lock['cohorts'].items():
        ids=cohort['ids'];g=np.array([i.split('_')[0] for i in ids])
        folders={'learned':MOTOR/label/'learned','scripted':(MOTOR/'fresh/scripted' if label=='fresh' else ROOT/'identity/visual')}
        sources={name:forks(path,48) for name,path in folders.items()}
        for uid,r in sources['learned'].items():
            if r['verified_fork']!=sources['scripted'][uid]['verified_fork']:raise ValueError('Motor and scripted forks differ '+uid)
        comp={};returns={}
        for method,selected in cohort['policies'].items():
            decisions=np.array(selected,dtype=bool);chosen={}
            for executor,rows in sources.items():
                y=[]
                for key,bit in zip(ids,decisions):
                    uid,color=key.rsplit('_',1);target=int(color=='red')
                    y.append(int(rows[uid]['success'][target+1 if bit else 0][target]))
                chosen[executor]=np.array(y)
            returns[method]=chosen
            comp[method]=dict(calls=int(decisions.sum()),successes={k:int(v.sum()) for k,v in chosen.items()},
                learned_minus_scripted=cluster_interval(chosen['learned']-chosen['scripted'],g))
        for key,chosen in returns.items():
            comp[key]['learned_minus_alternating']=cluster_interval(chosen['learned']-returns['fixed_alternating']['learned'],g)
            comp[key]['learned_minus_continue']=cluster_interval(chosen['learned']-returns['continue']['learned'],g)
            rate=comp[key]['calls']/len(ids)
            baseline=returns['continue']['learned']+rate*(returns['fixed_lift5_retry']['learned']-returns['continue']['learned'])
            comp[key]['learned_minus_uniform_at_calls']=cluster_interval(chosen['learned']-baseline,g)
        report[label]=dict(episodes=48,instructions=len(ids),groups=len(np.unique(g)),results=comp)
    write_json(MOTOR/'outcomes.json',dict(model=lock['model'],model_sha256=lock['model_sha256'],lock_sha256=digest(MOTOR/'motor_lock.json'),cohorts=report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('run','analyze'))
    a=p.parse_args();(run if a.stage=='run' else analyze)()
