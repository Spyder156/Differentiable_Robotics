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
from register import ROOT,FORK,OLD,arms,cases,register,seal,sha
from extensions import EXT,cohort,schedules,register_ext

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fair_motion_credit'))
from dispatch import SSH,INPUTS,command,pack

REMOTE='/workspace/aktok/care_study/pacing'
PARENT='/tmp/aktok_fair_motion_credit/motor_cf561dd718b4f2bb.pt'


def run(group,width,port,confirmation=False):
    register()
    src={n:(FORK/'producer'/n).read_bytes() for n in ('collect.py','pixel_model.py','prior_actor.py','onpolicy_collect.py')}
    src['care_observer.py']=(FORK/'producer/native.py').read_bytes()
    for n in ('native.py','phase.py','policy.py'):src[n]=(HERE/n).read_bytes()
    assert src['phase.py']==(FORK/'producer/phase.py').read_bytes()
    amplitude=group=='amplitude'
    if amplitude:
        from amplitude_protocol import QROOT,roster,conditions as scheduled,register_queue
    elif confirmation:
        from confirmation import QROOT,roster,conditions as scheduled,register_queue
    else:
        from queue_protocol import QROOT,roster,conditions as scheduled,register_queue
    register_queue()
    real='/dev/shm/aktok_care_pacing';name='amplitude'if amplitude else ('confirm_'if confirmation else 'queue_')+group;folder=QROOT/group
    driver='amplitude_native.py' if amplitude else ('confirm_native.py' if confirmation else 'queue_native.py')
    deps=('amplitude.py',) if amplitude else (() if confirmation else ('queue_geometry.py',))
    for n in (driver,*deps):src[n]=(HERE/n).read_bytes()
    if amplitude:src['tapes.json']=(EXT/'tapes.json').read_bytes()
    src['heads.pt']=(ROOT/'heads.pt').read_bytes()
    assert sha(ROOT/'heads.pt')==json.loads((ROOT/'weights_lock.json').read_text())['weights']
    if group=='test' or confirmation:
        second_root=EXT if confirmation else QROOT
        assert sha(second_root/'second.pt')==json.loads((second_root/'second_lock.json').read_text())['weights']
        src['second.pt']=(second_root/'second.pt').read_bytes()
    code=folder/'producer';code.mkdir(exist_ok=True,parents=True)
    for n,b in src.items():
        if (code/n).exists():assert (code/n).read_bytes()==b,n
        else:(code/n).write_bytes(b)
    command(f'mkdir -p {real}/{name} /workspace/aktok/care_study && (test -e {REMOTE} || ln -s {real} {REMOTE}) && test "$(readlink -f {REMOTE})" = {real} && tar -xf - -C {REMOTE}/{name}',input=pack(src))
    checksum=command(f'sha256sum {PARENT}',capture_output=True,text=True).stdout.split()[0]
    assert checksum==json.loads((ROOT/'protocol.json').read_text())['motor']
    weights={k:sha(OLD/'fits'/('true_'+k+'_11.pt'))for k in ('direct','turn')}
    rows=roster(group);conditions=scheduled(group)
    lockfile=folder/'lock.json'
    seal(lockfile,dict(code={n:hashlib.sha256(b).hexdigest()for n,b in src.items()},protocol=sha(QROOT/'protocol.json'),
         jobs=len(rows)*len(conditions),weights=weights,head=sha(ROOT/'heads.pt'),
         motor=checksum,program=sha(HERE/driver)))
    out=folder;target=out/'branches';target.mkdir(exist_ok=True,parents=True)
    alljobs=[dict(case=c,arm=arm)for arm in conditions for c in rows]
    while True:
        jobs=[j for j in alljobs if not (target/(j['case']['id']+'_'+j['arm']+'.npz')).is_file()][:96]
        if not jobs:break
        cmd=f'cd {REMOTE}/{name} && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && python -u native.py --inputs {INPUTS} --parent {PARENT} --width {width} --port {port}'
        cmd=cmd.replace('python -u native.py','python -u '+driver)+' --heads heads.pt --stage '+group
        if group=='test' or confirmation:cmd+=' --second second.pt'
        if amplitude:cmd+=' --tapes tapes.json'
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
    p=argparse.ArgumentParser();p.add_argument('group',choices=('shadow','train','validation','test','stock','repeat','amplitude'))
    p.add_argument('--width',type=int,default=4);p.add_argument('--port',type=int,default=27950)
    a=p.parse_args();run(a.group,a.width,a.port,a.group in ('stock','repeat'))
