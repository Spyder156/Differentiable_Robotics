"""Capacity-registered native schedule: all primary arms across 40 tasks and complete paired shadow controls."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from analyze import read
from cohorts import store
from lock import seal,sha
from supervise import PRIMARY,CONTROLS,SEEDS,condition,one_lock,receipt

SHADOW=(('geometry','native','normal'),*CONTROLS)


def cohorts(root):
    folder=root/'protocol/shadow';folder.mkdir(exist_ok=True,parents=True)
    pool=read(root/'protocol/wave1.jsonl')
    selected={(str(s),i) for s in ('spatial','object','goal') for i in (0,4,8)}|{('10',i) for i in (0,2,3,5,6,8)}
    store(folder/'all.jsonl',pool)
    store(folder/'c.jsonl',[r for r in pool if (r['suite'],r['task']) in selected])
    for block in ('a','b'):
        bank=read(root/'protocol'/f'wave1_{block}.jsonl')
        store(folder/(block+'.jsonl'),[r for r in bank if (r['suite'],r['task']) not in selected])


def shadow_lock(root,mode,seed,schedule,token):
    ck,src=receipt(root,mode,seed)
    scope=root/'protocol/shadow'
    name='shadow_'+condition(mode,seed,schedule,token)
    return seal(SimpleNamespace(root=root,model=name,seed=seed,kind='learned',schedule=schedule,token=token,weights=ck,
           source=[*src,scope/'ALLOCATION.md'],manifests=[scope/(k+'.jsonl') for k in ('all','a','b','c')]))


def schedule(root,block):
    if block!='c':
        for wave in (1,2,3):
            for seed in SEEDS:
                for mode,sched,tok in PRIMARY:
                    name=condition(mode,seed,sched,tok)
                    yield name,root/'protocol'/f'wave{wave}_{block}.jsonl',f'wave{wave}',None
    for seed in SEEDS:
        for mode,sched,tok in SHADOW:
            source=condition(mode,seed,sched,tok);name='shadow_'+source
            reuse=source if block!='c' and sched=='native' else None
            yield name,root/'protocol/shadow'/(block+'.jsonl'),'shadow',reuse


def reuse_reference(root,lock,rows,source):
    dest=root/'native/test'/lock['model']/'rows';dest.mkdir(exist_ok=True,parents=True)
    origin=root/'native/test'/source/'rows'
    original=json.loads((root/'protocol/locks'/(source+'.json')).read_text())
    for k in ('schedule','seed','token','weights_sha256','source_sha256','frame_stride','inference_vision_batch'):
        if k=='source_sha256':
            if any(lock[k].get(f)!=v for f,v in original[k].items()):raise ValueError('Reused control path or weight differs')
        elif original[k]!=lock[k]:raise ValueError('Reused control varies on '+k)
    for s in rows:
        fn=f"{s['suite']}_t{s['task']:02d}_i{s['init']:02d}.json"
        file=origin/fn;r=json.loads(file.read_text())
        if r['model']!=source or r['weights_sha256']!=lock['weights_sha256'] or not (root/r['trace_path']).exists():
            raise ValueError('Invalid physical reference for reuse')
        r.update(model=lock['model'],source_condition=source,source_row_sha256=sha(file),reused_physical_reference=True)
        tmp=dest/(fn+'.part');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(dest/fn)


def run(a):
    root=a.root.absolute();path=root/'native'/('worker_'+a.block);path.mkdir(exist_ok=True,parents=True)
    env={**os.environ,'PYTHONPATH':f'{root}/code:/workspace/encoder:/workspace/sim','HF_HOME':str(root.parent/'hf'),
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    for name,manifest,wave,reuse in schedule(root,a.block):
        lock=root/'protocol/locks'/(name+'.json')
        while not lock.exists():time.sleep(3)
        reg=json.loads(lock.read_text())
        if reg['seed'] not in a.seeds:continue
        rows=read(manifest)
        if sha(manifest) not in reg['manifest_sha256s']:raise ValueError('Native work outside registered cohort')
        marker=path/f'{wave}-{name}.complete';log=path/f'{wave}-{name}.log'
        if marker.is_file() and marker.read_text().strip()==str(len(rows)):continue
        print(wave,name,len(rows),flush=True)
        if reuse:reuse_reference(root,reg,rows,reuse)
        else:
            cmd=[sys.executable,'-u',str(root/'code/rollout.py'),'--manifest',str(manifest),'--kind',reg['kind'],'--model',name,
                   '--weights',reg['weights'],'--schedule',reg['schedule'],'--token',reg['token'],'--seed',str(reg['seed']),
                   '--lock',str(lock),'--parallel',str(a.parallel),'--port',str(a.port),'--frame-stride','8']
            with log.open('a') as f:
                for attempt in range(2):
                    rc=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
                    if rc==0:break
                    time.sleep(3)
                else:raise RuntimeError(f'Native execution failed twice: {log}')
        for s in rows:
            fn=f"{s['suite']}_t{s['task']:02d}_i{s['init']:02d}.json"
            r=json.loads((root/'native/test'/name/'rows'/fn).read_text())
            if r['weights_sha256']!=reg['weights_sha256'] or not (root/r['trace_path']).is_file():raise ValueError(f'Bad evidence {fn}')
        marker.write_text(str(len(rows))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('cohorts','seal','run'))
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--block',choices=('a','b','c'),default='a')
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS);p.add_argument('--parallel',type=int,default=4);p.add_argument('--port',type=int,default=17200);a=p.parse_args()
    if a.stage=='cohorts':cohorts(a.root)
    elif a.stage=='seal':
        for seed in SEEDS:
            for cfg in SHADOW:print(shadow_lock(a.root,*cfg[:1],seed,*cfg[1:]),flush=True)
    else:
        with ExitStack() as stack:
            for seed in sorted(set(a.seeds)):
                f=stack.enter_context((a.root/'native'/f'worker_{a.block}.seed{seed}.mutex').open('a'))
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(a)
