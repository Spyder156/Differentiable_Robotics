"""Launch isolated engines on the existing native host and stream each closed trajectory."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from register import ROOT,FORK,OLD,arms,cases,register,seal,sha
from extensions import EXT,cohort,schedules,register_ext

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fair_motion_credit'))
from dispatch import SSH,INPUTS,command,pack

REMOTE='/workspace/aktok/care_study/pacing'
PARENT='/tmp/aktok_fair_motion_credit/motor_cf561dd718b4f2bb.pt'


def run(group,width,port):
    register()
    src={n:(FORK/'producer'/n).read_bytes() for n in ('collect.py','pixel_model.py','prior_actor.py','onpolicy_collect.py')}
    src['care_observer.py']=(FORK/'producer/native.py').read_bytes()
    for n in ('native.py','phase.py','policy.py'):src[n]=(HERE/n).read_bytes()
    assert src['phase.py']==(FORK/'producer/phase.py').read_bytes()
    real='/dev/shm/aktok_care_pacing'
    name=group
    extra=group in ('donor','on_source','on_validation','on_test')
    folder=EXT/group if extra else ROOT/group
    if extra:
        register_ext()
        src['extra_native.py']=(HERE/'extra_native.py').read_bytes()
        if group=='donor':src['tapes.json']=(EXT/'tapes.json').read_bytes()
        if group=='on_test':
            assert sha(EXT/'second.pt')==json.loads((EXT/'second_lock.json').read_text())['weights']
            src['second.pt']=(EXT/'second.pt').read_bytes()
    if name=='learned' or extra:
        import torch
        parent=ROOT/'heads.pt'
        assert sha(parent)==json.loads((ROOT/'weights_lock.json').read_text())['weights']
        src['heads.pt']=parent.read_bytes()
    code=folder/'producer';code.mkdir(exist_ok=True,parents=True)
    for n,b in src.items():
        if (code/n).exists():assert (code/n).read_bytes()==b,n
        else:(code/n).write_bytes(b)
    command(f'mkdir -p {real}/{name} /workspace/aktok/care_study && (test -e {REMOTE} || ln -s {real} {REMOTE}) && test "$(readlink -f {REMOTE})" = {real} && tar -xf - -C {REMOTE}/{name}',input=pack(src))
    checksum=command(f'sha256sum {PARENT}',capture_output=True,text=True).stdout.split()[0]
    assert checksum==json.loads((ROOT/'protocol.json').read_text())['motor']
    weights={k:sha(OLD/'fits'/('true_'+k+'_11.pt'))for k in ('direct','turn')}
    roster=cases(group) if group in ('sentinel','calibration')else cases('final')
    if extra:roster=cohort(group)
    conditions=schedules(group) if extra else arms(group)
    lockfile=folder/'lock.json'
    seal(lockfile,dict(code={n:hashlib.sha256(b).hexdigest()for n,b in src.items()},protocol=sha(ROOT/'protocol.json'),
         jobs=len(roster)*len(conditions),weights=weights,head=sha(ROOT/'heads.pt')if group=='learned'else None,
         motor=checksum,program=sha(HERE/'native.py')))
    out=folder;target=out/'branches';target.mkdir(exist_ok=True,parents=True)
    alljobs=[dict(case=c,arm=arm)for arm in conditions for c in roster]
    while True:
        jobs=[j for j in alljobs if not (target/(j['case']['id']+'_'+j['arm']+'.npz')).is_file()][:96]
        if not jobs:break
        cmd=f'cd {REMOTE}/{name} && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && python -u native.py --inputs {INPUTS} --parent {PARENT} --width {width} --port {port}'
        if group=='learned':cmd+=' --heads heads.pt'
        if extra:
            cmd=cmd.replace('python -u native.py','python -u extra_native.py')+' --heads heads.pt --stage '+group
            if group=='donor':cmd+=' --tapes tapes.json'
            if group=='on_test':cmd+=' --second second.pt'
        expected={'branches/'+j['case']['id']+'_'+j['arm']+'.npz' for j in jobs}
        with (out/'native.log').open('ab',buffering=0)as log, subprocess.Popen(SSH+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as p:
            p.stdin.write((json.dumps(dict(jobs=jobs,lock=sha(lockfile),weights=weights))+'\n').encode())
            for k in ('direct','turn'):
                data=(OLD/'fits'/('true_'+k+'_11.pt')).read_bytes()
                p.stdin.write(struct.pack('>Q',len(data)));p.stdin.write(data)
            p.stdin.flush()
            for line in p.stdout:
                r=json.loads(line);assert r['name'] in expected and 0<r['size']<60_000_000
                raw=p.stdout.read(r['size']);assert hashlib.sha256(raw).hexdigest()==r['sha']
                dst=out/r['name'];tmp=dst.with_suffix('.part')
                with tmp.open('wb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
                tmp.replace(dst)
                with (out/'transport.jsonl').open('a')as f:f.write(json.dumps(dict(**r,time=datetime.now(timezone.utc).isoformat()))+'\n')
                p.stdin.write((r['sha']+'\n').encode());p.stdin.flush();expected.remove(r['name'])
            if p.wait():raise RuntimeError(f'Native session failure; see {out}/native.log')
            assert not expected
    seal(out/'collected.json',dict(count=len(alljobs),transport=sha(out/'transport.jsonl'),lock=sha(lockfile)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=('sentinel','calibration','reference','constant','learned','donor','on_source','on_validation','on_test'))
    p.add_argument('--width',type=int,default=4);p.add_argument('--port',type=int,default=27950)
    a=p.parse_args();run(a.group,a.width,a.port)
