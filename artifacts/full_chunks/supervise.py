"""Run registered controller arms on the same physical task initializations per device."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from lock import seal,sha

SEEDS=(11,22,33)
PRIMARY=(('geometry','native','normal'),('fixed','native','normal'),('free','native','normal'))
CONTROLS=(('geometry','quota40','normal'),('geometry','fixed10','normal'),
          ('geometry','phase_random','normal'),('geometry','fixed10','zero'),('geometry','fixed10','previous'))


def condition(mode,seed,schedule,token):
    if mode=='anchor':return 'anchor_fixed10'
    return f'{mode}_s{seed}_{schedule}'+('' if token=='normal' else '_'+token)


def receipt(root,mode,seed):
    ck=root/'models'/f'{mode}_s{seed}.pt';cal=ck.with_suffix('.json')
    if not ck.is_file() or not cal.is_file():return None
    try:data=json.loads(cal.read_text())
    except json.JSONDecodeError:return None
    manifest=root/'cache/manifest.json'
    if data['seed']!=seed or data['mode']!=mode or data['sha256']!=sha(ck) or data['manifest_sha256']!=sha(manifest):
        raise ValueError(f'Calibration, training data or checkpoint mismatch for {ck}')
    return ck,[cal,manifest]


def one_lock(root,mode,seed,schedule,token):
    if mode=='anchor':artifacts=(root.parent/'tokenizer5/tok7_lang_fixed10/model.pt',[])
    else:artifacts=receipt(root,mode,seed)
    if artifacts is None:return None
    ck,sources=artifacts
    return seal(SimpleNamespace(root=root,model=condition(mode,seed,schedule,token),seed=seed,
                    kind='anchor' if mode=='anchor' else 'learned',schedule=schedule,token=token,
                    weights=ck,source=sources))


def all_jobs():
    for wave in (1,2,3):
        for seed in SEEDS:
            for mode,schedule,token in PRIMARY:yield wave,mode,seed,schedule,token
        yield wave,'anchor',11,'fixed10','normal'
        for seed in SEEDS:
            for mode,schedule,token in CONTROLS:yield wave,mode,seed,schedule,token


def ready(root):
    banks=[]
    for wave,mode,seed,schedule,token in all_jobs():
        if wave!=1:break
        p=one_lock(root,mode,seed,schedule,token)
        if p:banks.append(p)
    return banks


def launch(args):
    root=args.root.absolute();logs=root/'native'/('worker_'+args.device_block);logs.mkdir(exist_ok=True,parents=True)
    env={**os.environ,'HF_HOME':str(root.parent/'hf'),'PYTHONPATH':f'{root}/code:/workspace/encoder:/workspace/sim',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    for wave,mode,seed,schedule,token in all_jobs():
        name=condition(mode,seed,schedule,token);manifest=root/'protocol'/f'wave{wave}_{args.device_block}.jsonl'
        lock=root/'protocol/locks'/(name+'.json')
        if args.device_block=='a':
            while not one_lock(root,mode,seed,schedule,token):time.sleep(5)
        while not lock.is_file():time.sleep(5)
        reg=json.loads(lock.read_text())
        while not Path(reg['weights']).is_file():time.sleep(5)
        log=logs/f'wave{wave}-{name}.log'
        cmd=[sys.executable,'-u',str(root/'code/rollout.py'),'--manifest',str(manifest),'--kind',reg['kind'],
             '--model',name,'--weights',reg['weights'],'--schedule',schedule,'--token',token,'--seed',str(seed),
             '--lock',str(lock),'--parallel',str(args.parallel),'--port',str(args.port),'--frame-stride','8']
        print('native',args.device_block,'wave',wave,name,flush=True)
        with log.open('a') as out:
            rc=subprocess.run(cmd,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
            if rc!=0:
                time.sleep(3)
                rc=subprocess.run(cmd,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
                if rc:raise RuntimeError(f'Native rollout failed twice; see {log}')
        specs=[json.loads(s) for s in manifest.read_text().splitlines() if s]
        for r in specs:
            dest=root/'native/test'/name/'rows'/f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}.json"
            row=json.loads(dest.read_text())
            if row['weights_sha256']!=reg['weights_sha256'] or not (root/row['trace_path']).is_file():
                raise ValueError(f'Invalid native outcome/recording {dest}')
        (logs/f'wave{wave}-{name}.complete').write_text(str(len(specs))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','run'))
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--device-block',choices=('a','b'),default='a')
    p.add_argument('--parallel',type=int,default=4);p.add_argument('--port',type=int,default=17200)
    a=p.parse_args()
    if a.stage=='seal':print('sealed',len(ready(a.root)))
    else:
        a.root.joinpath('native').mkdir(exist_ok=True)
        with a.root.joinpath('native','worker_'+a.device_block+'.mutex').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);launch(a)
