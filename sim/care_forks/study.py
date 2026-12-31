"""Register and stream native goal-return triplets and their query-matched controls."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fair_motion_credit'))
from dispatch import SSH,INPUTS,command,pack
from protocol import digest,record as write_record
sys.path.pop(0)

def record(path,value,immutable=False):
    """Normalize tuples and JSON keys before an immutable read-back comparison."""
    write_record(path,json.loads(json.dumps(value,allow_nan=False)),immutable)

H=Path('/media/raghav/HardDrive1/ActionTokenisation')
ROOT=H/'care_study/forks'
OLD=H/'fair_motion/credit/mature'
REMOTE='/workspace/aktok/care_study/forks'
REAL='/dev/shm/aktok_care_forks_code'
PARENT='/tmp/aktok_fair_motion_credit/motor_cf561dd718b4f2bb.pt'
ARMS=('normal','slow','hold_refresh','hold','normal_refresh','refresh_now')
SEEDS=(11,22,33)


def register():
    ROOT.mkdir(exist_ok=True,parents=True)
    weights={k:digest(OLD/'fits'/('true_'+k+'_11.pt'))for k in ('direct','turn')}
    sources={n:(OLD/'producer'/n).read_bytes()for n in ('collect.py','pixel_model.py','prior_actor.py','onpolicy_collect.py')}
    sources.update({'native.py':(HERE/'native.py').read_bytes(),'phase.py':(HERE.parent/'care_pacing/phase.py').read_bytes()})
    code=ROOT/'producer';code.mkdir(exist_ok=True)
    for name,b in sources.items():
        p=code/name
        if p.is_file():assert p.read_bytes()==b
        else:p.write_bytes(b)
    tasks=['spatial','object','goal'];roster=[]
    for split,layouts,ids in [('fit',(4,14,27),[(k,t)for t in range(6)for k in tasks]),
                  ('validation',(26,),[(k,t)for t in range(6)for k in tasks]),
                  ('test',(21,43),[(k,t)for t in (0,3,6,7,8,9)for k in tasks]+[('10',i)for i in range(10)])]:
        for layout in layouts:
            for suite,task in ids:
                scene=f'{suite}_t{task:02d}_i{layout:02d}'
                for s,stratum in enumerate(('uniform','quiet','sharp')):
                    pre=hashlib.sha256(('care onset '+scene).encode()).digest()
                    seek=20+pre[s]%74
                    roster.append(dict(id=scene+'_'+stratum,scene=scene,suite=suite,task=task,layout=layout,stratum=stratum,split=split,seek=seek,
                            exposure='long_unseen'if suite=='10'else'fork_unseen'if task>=6 else'fork_familiar'))
    # Work in balanced source cohorts before expanding layouts, then validation, then the sealed test.
    record(ROOT/'roster.json',roster,True)
    record(ROOT/'registration.json',dict(roster=digest(ROOT/'roster.json'),weights=weights,parent=digest(H/'fair_motion/models/fixed_11_9600.pt'),
        code={k:hashlib.sha256(v).hexdigest()for k,v in sources.items()},arms=list(ARMS),split_counts=dict(Counter(x['split']for x in roster)),
        selection='Single causal fork on regular-ten actual motor history. Look only at eligible ages3..5, after the deterministic hash-derived seek tick. Quiet and sharp use lower/upper quartile ranks of the current full-96D unsigned normalized change in tangent against prior eligible bends in the same physical episode. Uniform admits first eligible time. Up to40-control follow-through before fallback; never reached retained. Pre-fork scalar is signed projection on plan/context axis, raw bend length also retained. At least six previous eligible measurements.',
        treatment='Regular tenth-control updates throughout. Slow integrates 0.5 ordered-plan command units for 4 actual controls, then +1 from attained phase until regular query. Hold applies 4 zero arm rotations/translations, prior applied jaw. Hold_refresh obtains an extra fresh plan at t+4. Hold-only, normal+refresh at t+4, immediate refresh-only and ordinary untouched retained. Every query produces a full new ordered 20x7 plan with measured causal sensors. No phase/ground-truth inputs. Compare all denominators, pre-fork parity, actual calls and eventual official goal; the extra-call arms have different actual costs.',
        learning='Source-only ridge multi-output utility models; compare age/time, task/time, absolute motion, signed causal geometry, combined; select regularization on layout26 and evaluate score group generalization by held instruction and held start. Fit on layouts4,14,27 only, native actors fixed. Test deployments/branches at layouts21,43 in separate namespace. Preserve sparse goals and unchanged cases, disjoint nominal and correctly reached strict forks; no tuning on held targets.',
        physical_horizon='Native per-task simulator horizon or official full goal. No partial cumulative skill labels. Zero target outcomes in selection/fitting. Prior mature actor and observer trained on wider earlier study; task holdout here specifically refers to care-return supervision.'),True)
    return roster,sources,weights


def _collect(split,width,port):
    roster,src,weights=register();base=ROOT/split;base.mkdir(exist_ok=True);branches=base/'branches';branches.mkdir(exist_ok=True)
    if split=='test':assert (ROOT/'fits/lock.json').exists(),'source-only value fits must be frozen first'
    stage=f'mkdir -p {REAL} /workspace/aktok/care_study && (test -e {REMOTE} || ln -s {REAL} {REMOTE}) && test "$(readlink -f {REMOTE})" = {REAL} && tar -xf - -C {REMOTE}'
    command(stage,input=pack(src));lock=digest(ROOT/'registration.json')
    jobs=[{'case':c,'arm':a}for c in roster if c['split']==split for a in ARMS]
    journal=base/'transport.jsonl'
    metadata={r['name']:r for r in (json.loads(line)for line in journal.read_text().splitlines())}if journal.exists()else {}
    acknowledged={name for name,r in metadata.items()if (base/name).exists() and digest(base/name)==r['sha']}
    while True:
        todo=[j for j in jobs if 'branches/'+j['case']['id']+'_'+j['arm']+'.npz' not in acknowledged][:108]
        if not todo:return
        names={'branches/'+j['case']['id']+'_'+j['arm']+'.npz' for j in todo}
        cmd=f'cd {REMOTE} && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && python -u native.py --inputs {INPUTS} --parent {PARENT} --width {width} --port {port}'
        with (base/'native.log').open('ab',buffering=0)as logs,subprocess.Popen(SSH+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logs)as proc:
            proc.stdin.write((json.dumps(dict(jobs=todo,lock=lock,weights=weights))+'\n').encode())
            for k in ('direct','turn'):
                p=OLD/'fits'/('true_'+k+'_11.pt');assert digest(p)==weights[k]
                proc.stdin.write(struct.pack('>Q',p.stat().st_size));proc.stdin.write(p.read_bytes())
            proc.stdin.flush()
            for row in proc.stdout:
                meta=json.loads(row);name=meta['name'];assert name in names and 0<meta['size']<30_000_000
                raw=proc.stdout.read(meta['size']);assert hashlib.sha256(raw).hexdigest()==meta['sha']
                path=base/name;tmp=path.with_suffix('.part')
                with tmp.open('wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
                tmp.replace(path)
                with (base/'transport.jsonl').open('a')as f:f.write(json.dumps(meta)+'\n')
                proc.stdin.write((meta['sha']+'\n').encode());proc.stdin.flush();names.remove(name);acknowledged.add(name)
            if proc.wait()!=0:raise RuntimeError('Native session exited; inspect '+str(base/'native.log'))
            assert not names


def collect(split,width,port):
    # Two independent cohorts may run on different engines. A cohort has exactly one binary transport writer.
    import fcntl
    path=ROOT/split
    path.mkdir(exist_ok=True,parents=True)
    with (path/'collector.lock').open('a')as marker:
        fcntl.flock(marker,fcntl.LOCK_EX)
        _collect(split,width,port)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('register','fit','validation','test'));p.add_argument('--width',type=int,default=3);p.add_argument('--port',type=int,default=27940)
    a=p.parse_args();register() if a.split=='register'else collect(a.split,a.width,a.port)
