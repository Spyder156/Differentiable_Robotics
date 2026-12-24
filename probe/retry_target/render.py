"""Render training-only visual pose calibration samples in the native simulator venv."""
import argparse
from pathlib import Path

import numpy as np
from robosuite.utils.camera_utils import get_camera_transform_matrix
from scipy.spatial.transform import Rotation
from native import MUG, MugTask


def render(args):
    task = MugTask()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        for init in range(args.starts):
            path = args.out / f'base_{init:02d}.npz'
            if path.exists():
                continue
            rng = np.random.default_rng(8910+init)
            task.reset(init)
            joint = task.objects[MUG].joints[0]
            original = task.sim.data.get_joint_qpos(joint).copy()
            rows = []
            for stage in range(4):
                task.sim.data.set_joint_qpos(joint, original)
                task.sim.forward()
                if stage:
                    dz = [.0, .17, .085, .04][stage]
                    task.move(task.nominal + [rng.uniform(-.035,.035), rng.uniform(-.035,.035), dz], -1, 25)
                for _ in range(args.samples):
                    q = original.copy()
                    q[:2] += rng.uniform([-.065,-.070],[.065,.070])
                    q[2] += rng.uniform(0,.015) if stage == 3 else 0.
                    base = Rotation.from_quat(q[[4,5,6,3]])
                    tilt = Rotation.from_euler('xyz',[rng.uniform(-.12,.12),rng.uniform(-.12,.12),rng.uniform(-.52,.52)])
                    q[3:] = (tilt*base).as_quat()[[3,0,1,2]]
                    task.sim.data.set_joint_qpos(joint,q)
                    task.sim.forward()
                    task.env._update_observables(force=True)
                    obs = task.env.env._get_observations()
                    rgb = np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
                    xyz, rot = task.body_pose(MUG)
                    rows.append((rgb,xyz,rot,stage))
            transform = get_camera_transform_matrix(task.sim,'agentview',128,128)
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:
                np.savez_compressed(f,rgb=np.stack([r[0] for r in rows]),
                         xyz=np.stack([r[1] for r in rows]),rot=np.stack([r[2] for r in rows]),
                         stage=np.array([r[3] for r in rows]),transform=transform,init=init)
            tmp.replace(path)
            print('calibration',init,len(rows),flush=True)
    finally:
        task.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--starts',type=int,default=30)
    p.add_argument('--samples',type=int,default=20)
    args=p.parse_args()
    if not 0<args.starts<=30:
        p.error('Auxiliary renderer is restricted to training scene IDs 0–29')
    render(args)
