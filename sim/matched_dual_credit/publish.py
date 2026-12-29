"""Run the small matched clock fit on RunPod and publish both unmodified-motor weights atomically."""
import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from datetime import datetime,timezone
from protocol import write,sha
from prepare import summarize


def publish(a):
    root=a.root;selected=root/a.stage
    targets=selected/'models';targets.mkdir(exist_ok=True,parents=True)
    if (targets/'decision_lock.json').is_file():
        if a.release:release(targets,a.publish)
        return
    data=summarize(root,a.waves,selected)
    assert {r['actor'] for r in data['rows']}=={sha(a.parent)},'Native parent differs from local motor'
    assert {i for i in (r['init'] for r in data['rows'])}.isdisjoint({12,42})
    assert all(not r['suite']=='10' for r in data['rows'])
    remote='/tmp/aktok_matched_dual_credit'
    ssh=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=15','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201']
    peer='root@213.173.110.156'
    cmd=['rsync','-rt','-e',shlex.join(ssh),str(Path(__file__).with_name('fit.py')),peer+':'+remote+'/']
    subprocess.run(cmd,check=True)
    env='PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1'
    run=f'cd {remote} && env {env} python fit.py --parent /tmp/aktok_matched_dual_native/models/fixed_11.pt --source-sha '+sha(selected/'source.json')+' --protocol '+sha(root/'protocol.json')
    output=subprocess.run([*ssh,peer,run],stdin=(selected/'source.npz').open('rb'),stdout=subprocess.PIPE,check=True)
    names=[f'reward_fixed_{m}_11.{e}' for m in ('turn','direct') for e in ('pt','json')]
    with tarfile.open(mode='r:',fileobj=io.BytesIO(output.stdout)) as pack:
        assert sorted(pack.getnames())==sorted(names)
        for name in names:
            file=targets/name;tmp=file.with_suffix(file.suffix+'.partial');tmp.write_bytes(pack.extractfile(name).read());tmp.replace(file)
    meta={m:json.loads((targets/f'reward_fixed_{m}_11.json').read_text()) for m in ('turn','direct')}
    for m,v in meta.items():
        assert v['parent_sha256']==sha(a.parent) and v['sha256']==sha(targets/f'reward_fixed_{m}_11.pt')
    assert meta['turn']['frozen_motor_sha256']==meta['direct']['frozen_motor_sha256'] and meta['turn']['trainable']==meta['direct']['trainable']
    write(targets/'decision_lock.json',dict(issued=datetime.now(timezone.utc).isoformat(),source=sha(selected/'source.json'),source_pair_count=len(data['rows']),sha256={n:sha(targets/n) for n in names}),True)
    print({m:{k:v[k] for k in ('selected','choice_changed_from_initial','gradient_first_step')} for m,v in meta.items()},flush=True)
    if a.release:release(targets,a.publish)


def release(targets,public):
    # Actors are published before their receipts, so consumers never observe a partial checkpoint.
    public.mkdir(exist_ok=True,parents=True)
    fields=json.loads((targets/'decision_lock.json').read_text())['sha256']
    for suffix in ('pt','json'):
        for name,checksum in fields.items():
            if not name.endswith('.'+suffix):continue
            dest=public/name
            if dest.is_file():
                assert sha(dest)==checksum,'Refusing to change released model'
                continue
            tmp=dest.with_suffix(dest.suffix+'.partial');tmp.write_bytes((targets/name).read_bytes())
            assert sha(tmp)==checksum;tmp.replace(dest)
    print('released',public,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--stage',default='primary');p.add_argument('--waves',type=int,default=5)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--publish',type=Path,required=True);p.add_argument('--release',action='store_true');publish(p.parse_args())
