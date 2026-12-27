"""Assemble portable follow-up runtimes beside a prepared primary camera-servo execution directory."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from protocol import sha, save


DATA = {
    'adaptive': ('protocol.json', 'fit.json', 'covariance_protocol.json', 'covariance_fit.json',
                 'prefix_commands.npz', 'jacobian.npz', 'posterior.npz'),
    'supervised_pose': ('protocol.json', 'fit.json', 'motion_protocol.json', 'motion_fit.json',
                        'prefix_commands.npz', 'pose.npz', 'motion.npz', 'coordinate_net.pt'),
}
CODE = {
    'adaptive': ('adaptive.py', 'adaptive_fit.py', 'adaptive_register.py', 'adaptive_native.py', 'covariance_fit.py'),
    'supervised_pose': ('adaptive.py', 'supervised_pose.py', 'pose_native.py', 'motion_pose.py'),
}


def copy_checked(source, target):
    if target.is_file():
        if sha(source) != sha(target):
            raise ValueError(f'Existing file differs from requested package: {target}')
        return
    shutil.copy2(source, target)


def prepare(study, repo, execution, kind):
    if sha(study / 'launch.json') != sha(execution / 'launch.json'):
        raise ValueError('Primary execution directory and source study have different launch locks')
    src = repo / 'sim' / 'dec28_servo'
    target = execution / kind
    target.mkdir(exist_ok=True)
    if kind == 'penalty':
        copy_checked(src / 'penalty_control.py', execution / 'penalty_control.py')
        copy_checked(study / 'penalty_protocol.json', execution / 'penalty_protocol.json')
        copy_checked(study / 'launch.json', target / 'launch.json')
        (study / kind).mkdir(exist_ok=True)
        copy_checked(study / 'launch.json', study / kind / 'launch.json')
        return
    archive = study / kind
    for name in DATA[kind]:
        copy_checked(archive / name, target / name)
    for name in CODE[kind]:
        copy_checked(src / name, target / name)
    hashes = {name: sha(target / name) for name in DATA[kind] + CODE[kind]}
    locks = (archive / 'launch.json', target / 'launch.json')
    for lock in locks:
        if lock.exists() and json.loads(lock.read_text())['files'] != hashes:
            raise ValueError(f'Existing supplementary launch differs: {lock}')
    existing = next((p for p in locks if p.exists()), None)
    prepared = (json.loads(existing.read_text()) if existing else
                dict(files=hashes, utc=datetime.now(timezone.utc).isoformat()))
    for lock in locks:
        if not lock.exists():
            save(lock, prepared)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('study', type=Path)
    p.add_argument('repo', type=Path)
    p.add_argument('execution', type=Path)
    p.add_argument('kind', choices=('penalty', *DATA))
    a = p.parse_args()
    prepare(a.study, a.repo, a.execution, a.kind)
