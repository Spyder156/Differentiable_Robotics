"""Render both camera streams of prespecified examples, with numerical replay validation."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import numpy as np
from protocol import write,sha


def capture(root):
    rows=json.loads((root/'primary/source.json').read_text())['rows'];groups={}
    for r in rows:
        if not r['exact'] or r['fork']<0:continue
        k=tuple(r['goals']);groups.setdefault(k,[]).append(r)
    def rank(r):return hashlib.sha256(('matched-dual-credit-illustration-v1/'+r['id']).encode()).hexdigest()
    chosen=[min(g,key=rank) for g in groups.values()]
    output=root/'replay';output.mkdir(exist_ok=True)
    write(output/'selection.json',dict(rule='One smallest SHA256 per attainable actual paired outcome class. Unreached opportunities and unmatched pairs excluded only from the illustrative sample.',cases=[r['id'] for r in chosen]),True)
    ssh=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=15','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201']
    peer='root@213.173.110.156';remote='/tmp/aktok_matched_dual_credit';native='/tmp/aktok_matched_dual_native'
    subprocess.run(['rsync','-rt','-e',shlex.join(ssh),str(Path(__file__).with_name('replay.py')),str(Path(__file__).with_name('release_engines.py')),peer+':'+remote+'/'],check=True)
    if (root/'blind_extension/acquisition.complete').exists():
        release=subprocess.run([*ssh,peer,'python '+remote+'/release_engines.py'],stdout=subprocess.PIPE,check=True)
        write(output/'engines_released.json',json.loads(release.stdout))

    for r in chosen:
        for k,arm in enumerate(('now','wait')):
            file=output/(r['id']+'_'+arm+'.npz')
            if file.is_file():continue
            original=root/'branches'/file.name
            with np.load(original) as src:
                b=io.BytesIO();np.savez_compressed(b,**{key:src[key] for key in ('a','front_hash','wrist_hash','q_hash','physics')},
                    case=json.dumps(dict(suite=r['suite'],task=r['task'],init=r['init'],fork=r['fork'],goal=r['goals'][k],arm=arm,id=r['id'],source=sha(original))))
            shell=f'cd {remote} && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={native}/inputs BASE_SIM_SERVER={native}/inputs/sim_server.py LIBERO_CONFIG_PATH=/workspace/sim/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python replay.py'
            result=subprocess.run([*ssh,peer,shell],input=b.getvalue(),stdout=subprocess.PIPE,check=True)
            with np.load(io.BytesIO(result.stdout)) as z:
                err=json.loads(str(z['errors']));assert int(z['goal'])==r['goals'][k] and err['physics']==err['q_hash']==0,(r['id'],err)
                print(r['id'],arm,err,flush=True)
            tmp=file.with_suffix('.part');tmp.write_bytes(result.stdout);tmp.replace(file)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);capture(p.parse_args().root)
