"""Build a self-contained primary execution directory from an existing local study; no network access."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from protocol import sha,save


def package(study,camera,repo,dest):
    dest.mkdir(exist_ok=True,parents=True);src=repo/'sim/dec28_servo';up=repo/'encoder/dec28_straight'
    files={k:study/k for k in ('fit.json','protocol.json','prefix_commands.npz','raw_inverse.pt','straight_inverse.pt','forward.npz')}
    files.update({k:src/k for k in ('native.py','protocol.py','control.py')})
    files.update({k:up/k for k in ('straight_model.py','pixel_camera.py')})
    files.update({'sim_client.py':repo/'sim/sim_client.py','small_straight_11.pt':camera/'guarded/models/small_straight_11.pt','projections.npz':camera/'runtime/projections.npz'})
    for name,path in files.items():
        target=dest/name
        if target.exists() and sha(target)!=sha(path):raise ValueError(f'Existing different file {target}')
        if not target.exists():shutil.copy2(path,target)
    server=dest/'server.py';tmp=dest/'server.generated.py'
    subprocess.run([sys.executable,str(src/'build_server.py'),str(repo/'sim/sim_server.py'),str(tmp)],check=True)
    if server.exists() and sha(server)!=sha(tmp):raise ValueError('Existing simulator source differs')
    tmp.replace(server);files['server.py']=server
    hashes={name:sha(dest/name) for name in files}
    for lock in (dest/'launch.json',study/'launch.json'):
        if lock.exists() and json.loads(lock.read_text())['sources']!=hashes:raise ValueError(f'Existing launch lock differs at {lock}')
    existing=next((p for p in (study/'launch.json',dest/'launch.json') if p.exists()),None)
    spec=json.loads(existing.read_text()) if existing else dict(sources=hashes,created=datetime.now(timezone.utc).isoformat(),original_source_camera='Frozen local DINOv2-base, source regional PCA, guarded straight seed 11.')
    for lock in (dest/'launch.json',study/'launch.json'):
        if not lock.exists():save(lock,spec)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('camera_study',type=Path);p.add_argument('repo',type=Path);p.add_argument('execution_directory',type=Path);a=p.parse_args();package(a.study,a.camera_study,a.repo,a.execution_directory)
