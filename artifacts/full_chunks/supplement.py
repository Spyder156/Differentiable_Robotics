"""Run and audit complete, same-device physical INERTIA interventions on a dedicated node."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from analyze import read
from lock import sha


def groups():
    pix=('pixel_frozen_s11_quota40','pixel_adapted_s11_quota40')
    for split in ('validation','test'):
        for name in pix:yield 'secondary/pixel_'+split,name,'val' if split=='validation' else 'test'
    for name in ('inertia_geometry_s11_quota40','inertia_free_s11_quota40','inertia_geometry_s11_quota40_masked'):
        yield 'wave1',name,'test'


def run(a):
    root=a.root.absolute();folder=root/'native/worker_d';folder.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'PYTHONPATH':f'{root}/code:/workspace/encoder:/workspace/sim','HF_HOME':str(root.parent/'hf'),
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    for stem,name,namespace in groups():
        manifest=root/'protocol'/(stem+'.jsonl');lock=root/'protocol/locks'/(name+'.json')
        reg=json.loads(lock.read_text());rows=read(manifest)
        if sha(manifest) not in reg['manifest_sha256s']:raise ValueError('Unregistered supplemental cohort')
        adapted=name.startswith('pixel_adapted');entry='pixel_rollout.py' if adapted else 'rollout.py'
        cmd=[sys.executable,'-u',str(root/'code'/entry),'--manifest',str(manifest),'--kind','learned','--model',name,
             '--weights',reg['weights'],'--schedule','quota40','--token','normal','--seed','11','--lock',str(lock),
             '--parallel',str(a.parallel),'--port',str(a.port),'--frame-stride','8','--inertia']
        if adapted:cmd+=['--adapt-vision',reg['weights']]
        if reg['mask_inertia']:cmd+=['--mask-inertia']
        log=folder/(namespace+'_'+name+'.log')
        with log.open('a') as f:
            for attempt in range(2):
                print(namespace,name,len(rows),flush=True)
                rc=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
                if rc==0:break
                time.sleep(3)
            else:raise RuntimeError(f'Failed after retry: {log}')
        for r in rows:
            key=f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}.json"
            out=json.loads((root/'native'/namespace/name/'rows'/key).read_text())
            if out['weights_sha256']!=reg['weights_sha256'] or not (root/out['trace_path']).exists():raise ValueError(key)
        (folder/(namespace+'_'+name+'.complete')).write_text(str(len(rows))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'))
    p.add_argument('--parallel',type=int,default=4);p.add_argument('--port',type=int,default=17320);run(p.parse_args())
