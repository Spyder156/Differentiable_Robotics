"""Physically deploy the phase-completion quartet only after all mandatory work is archived."""
import argparse
from datetime import datetime,timedelta,timezone
import hashlib
import json
import struct
import subprocess
import time
from study import ROOT,HERE,REAL,OLD,INPUTS,PARENT,SSH,command,pack,digest,record
from query_phase import OUT,ARMS,register

def main(run):
    cases=register();src={p.name:p.read_bytes()for p in (ROOT/'producer').glob('*.py')};src['query_native.py']=(HERE/'query_native.py').read_bytes()
    weights=json.loads((ROOT/'registration.json').read_text())['weights'];params=OUT/'runtime_lock.json'
    record(params,dict(program=digest(HERE/'query_native.py'),protocol=digest(OUT/'protocol.json'),parent=json.loads((ROOT/'registration.json').read_text())['parent'],
        observers=weights,source={k:hashlib.sha256(v).hexdigest()for k,v in src.items()},arms=list(ARMS)),True)
    if not run:return
    assert (ROOT/'complete.json').is_file() and (ROOT/'jaw_factorial/complete.json').is_file() and (OUT/'capacity_release.json').is_file(),'Requires actual leave from both native owners'
    path=REAL+'/query_completion';command(f'mkdir -p {path} && tar -xf - -C {path}',input=pack(src));(OUT/'branches').mkdir(exist_ok=True)
    lock=digest(params);cutoff=datetime(2026,12,31,13,32,tzinfo=timezone.utc);st=time.monotonic();finished=0
    for offset in range(0,len(cases),8):
        group=cases[offset:offset+8]
        archive=OUT/'transport.jsonl';old={x['name']:x for x in map(json.loads,archive.read_text().splitlines())}if archive.is_file()else {}
        jobs=[dict(case=c,arm=a)for c in group for a in ARMS if not ('branches/'+c['id']+'_'+a+'.npz'in old and (OUT/'branches'/(c['id']+'_'+a+'.npz')).is_file())]
        if not jobs:finished+=len(group);continue
        reserve=max(8*60,(time.monotonic()-st)*len(group)/max(finished,1)*1.7)if finished else 9*60
        if datetime.now(timezone.utc)+timedelta(seconds=reserve)>cutoff:break
        cmd=f'cd {path} && export PYTHONPATH={path}:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && python -u query_native.py --inputs {INPUTS} --parent {PARENT} --width 3 --port 27940'
        with (OUT/'native.log').open('ab',buffering=0)as log,subprocess.Popen(SSH+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
            proc.stdin.write((json.dumps(dict(jobs=jobs,lock=lock,weights=weights))+'\n').encode())
            for mode in ('direct','turn'):
                f=OLD/'fits'/('true_'+mode+'_11.pt');assert digest(f)==weights[mode]
                proc.stdin.write(struct.pack('>Q',f.stat().st_size));proc.stdin.write(f.read_bytes())
            proc.stdin.flush();pending={'branches/'+j['case']['id']+'_'+j['arm']+'.npz' for j in jobs}
            for line in proc.stdout:
                m=json.loads(line);assert m['name']in pending and 0<m['size']<30_000_000
                b=proc.stdout.read(m['size']);assert hashlib.sha256(b).hexdigest()==m['sha'];f=OUT/m['name'];tmp=f.with_suffix('.part');tmp.write_bytes(b);tmp.replace(f)
                with archive.open('a')as w:w.write(json.dumps(m)+'\n')
                proc.stdin.write((m['sha']+'\n').encode());proc.stdin.flush();pending.remove(m['name'])
            assert proc.wait()==0 and not pending
        finished+=len(group)
        record(OUT/'wave.json',dict(complete_cases=finished,registered=len(cases),end=datetime.now(timezone.utc).isoformat()))
    record(OUT/'native_complete.json',dict(completed=finished,registered=len(cases),runtime=lock,transport=digest(OUT/'transport.jsonl')if finished else None),True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');main(p.parse_args().run)
