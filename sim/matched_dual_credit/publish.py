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
    spec=json.loads((root/'protocol.json').read_text())
    assert spec.get('base_mode')==a.own, 'Select the physically registered parent mode before fitting or staging weights'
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
    parent_name='fixed_11' if a.own is None else a.own+'_11'
    run=f'cd {remote} && env {env} python fit.py --parent /tmp/aktok_matched_dual_native/models/{parent_name}.pt --source-sha '+sha(selected/'source.json')+' --protocol '+sha(root/'protocol.json')
    if a.own is not None:run+=' --own '+a.own
    output=subprocess.run([*ssh,peer,run],stdin=(selected/'source.npz').open('rb'),stdout=subprocess.PIPE,check=True)
    modes=['turn','direct'] if a.own is None else [a.own]
    prefix='reward_fixed_' if a.own is None else 'reward_own_'
    names=[f'{prefix}{m}_11.{e}' for m in modes for e in ('pt','json','final100.pt')]
    with tarfile.open(mode='r:',fileobj=io.BytesIO(output.stdout)) as pack:
        assert sorted(pack.getnames())==sorted(names)
        for name in names:
            file=targets/name;tmp=file.with_suffix(file.suffix+'.partial');tmp.write_bytes(pack.extractfile(name).read());tmp.replace(file)
    meta={m:json.loads((targets/f'{prefix}{m}_11.json').read_text()) for m in modes}
    for m,v in meta.items():
        assert v['parent_sha256']==sha(a.parent) and v['sha256']==sha(targets/f'{prefix}{m}_11.pt')
        assert v['last_update_sha256']==sha(targets/f'{prefix}{m}_11.final100.pt')
    assert len({v['frozen_motor_sha256'] for v in meta.values()})==len({v['trainable'] for v in meta.values()})==1
    write(targets/'decision_lock.json',dict(issued=datetime.now(timezone.utc).isoformat(),source=sha(selected/'source.json'),source_pair_count=len(data['rows']),sha256={n:sha(targets/n) for n in names}),True)
    print({m:{k:v[k] for k in ('selected','choice_changed_from_initial','gradient_first_step')} for m,v in meta.items()},flush=True)
    if a.release:release(targets,a.publish)


def release(targets,public):
    # Actors are published before their receipts, so consumers never observe a partial checkpoint.
    public.mkdir(exist_ok=True,parents=True)
    fields=json.loads((targets/'decision_lock.json').read_text())['sha256']
    for suffix in ('pt','json'):
        for name,checksum in fields.items():
            if not name.endswith('.'+suffix) or name.endswith('.final100.pt'):continue
            dest=public/name
            if dest.is_file():
                assert sha(dest)==checksum,'Refusing to change released model'
                continue
            tmp=dest.with_suffix(dest.suffix+'.partial');tmp.write_bytes((targets/name).read_bytes())
            assert sha(tmp)==checksum;tmp.replace(dest)
    # If either primary mode falls back to initialization, stage the real final fit of both modes
    # together on the prespecified balanced target panel. Their selected primary weights stay sealed.
    tags=[f'reward_fixed_{m}_11' for m in ('turn','direct')]
    if all((targets/(t+'.json')).is_file() for t in tags) and any(json.loads((targets/(t+'.json')).read_text())['selected']==0 for t in tags):
        for tag in tags:
            old=json.loads((targets/(tag+'.json')).read_text());name=tag.replace('reward_fixed_','reward_final100_')
            data=(targets/(tag+'.final100.pt')).read_bytes()
            tmp=public/(name+'.partial');dest=public/(name+'.pt')
            if not dest.exists():
                tmp.write_bytes(data);tmp.replace(dest)
            assert sha(dest)==old['last_update_sha256']
            write(public/(name+'.json'),dict(sha256=sha(dest),mode=old['mode'],updates=100,seed=11,
                selected_primary_updates=old['selected'],conditional_diagnostic='Prespecified final fit of both readouts if either held-layout selection retained initialization.',
                protocol=old['protocol'],source=old['source'],parent_sha256=old['parent_sha256'],frozen_motor_sha256=old['frozen_motor_sha256']),True)
    print('released',public,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--stage',default='primary');p.add_argument('--waves',type=int,default=5)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--publish',type=Path,required=True);p.add_argument('--release',action='store_true');p.add_argument('--own',choices=['direct','turn']);publish(p.parse_args())
