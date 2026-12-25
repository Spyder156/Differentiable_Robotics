"""After mandatory local work, benchmark the untouched anchor and extend the sealed control panel."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from deadline import read
from lock import sha
from supervise import condition,CONTROLS,SEEDS


def until(files,deadline):
    while not all(p.is_file() for p in files):
        if time.time()>=deadline:return False
        time.sleep(10)
    return True


def native(root,tag,manifest,block,port,width,deadline):
    area=root/'native'/f'worker_{block}';marker=area/f'expanded-{manifest.stem}-{tag}.complete'
    if marker.is_file():return True
    regpath=root/'protocol/locks'/(tag+'.json');r=json.loads(regpath.read_text())
    if sha(manifest) not in r['manifest_sha256s']:raise ValueError('Unregistered physical cohort')
    env={**os.environ,'PYTHONPATH':f'{root}/code:/workspace/encoder:/workspace/sim','HF_HOME':str(root.parent/'hf'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
    cmd=[sys.executable,'-u',str(root/'code/rollout.py'),'--manifest',str(manifest),'--kind',r['kind'],'--model',tag,'--weights',r['weights'],
         '--schedule',r['schedule'],'--token',r['token'],'--seed',str(r['seed']),'--lock',str(regpath),'--parallel',str(width),'--port',str(port),'--frame-stride','8']
    for attempt in range(2):
        remaining=deadline-time.time()
        if remaining<20:return False
        with (area/f'expanded-{manifest.stem}-{tag}.log').open('a') as out:
            child=subprocess.Popen(cmd,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            try:ret=child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM);child.wait();return False
        if ret==0:break
        time.sleep(3)
    else:raise RuntimeError('Expanded rollout failed '+tag)
    for scene in read(manifest):
        key=f"{scene['suite']}_t{scene['task']:02d}_i{scene['init']:02d}.json"
        raw=json.loads((root/'native/test'/tag/'rows'/key).read_text())
        if raw['weights_sha256']!=r['weights_sha256'] or not (root/raw['trace_path']).is_file():raise ValueError('Incomplete native evidence '+key)
    marker.write_text(str(len(read(manifest)))+'\n');return True


def run(a):
    root=a.root.absolute();area=root/'native'/f'worker_{a.block}';proto=root/'protocol';b=a.block
    deadline=datetime.fromisoformat(a.stop_utc).astimezone(timezone.utc).timestamp()
    if a.stage=='anchor':
        blockers=[area/f'shadow-shadow_{condition(m,s,c,t)}.complete' for s in SEEDS for m,c,t in CONTROLS]
        if not until(blockers,deadline):return
        for w in (1,2,3):
            if not native(root,'anchor_fixed10',proto/f'wave{w}_{b}.jsonl',b,a.port,a.parallel,deadline):return
        (area/'full-anchor.complete').write_text('80\n')
    else:
        if not until([area/'full-anchor.complete'],deadline):return
        for w in (2,3):
            for s in a.seeds:
                for mode,c,tok in CONTROLS:
                    tag=condition(mode,s,c,tok)
                    if not native(root,tag,proto/f'wave{w}_{b}.jsonl',b,a.port,a.parallel,deadline):return


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('anchor','controls'));p.add_argument('--block',required=True,choices=('a','b'))
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--port',type=int,required=True);p.add_argument('--parallel',type=int,default=4)
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS);p.add_argument('--stop-utc',default='2026-12-25T17:30:00+00:00');run(p.parse_args())
