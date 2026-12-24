"""Training-only counterbalanced calibration images for two mug identities and the gripper."""
import argparse
from pathlib import Path
import numpy as np
from twin import Twin,MUGS
from generate import save_npz


def run(folder):
    out=folder/'localizer_data';out.mkdir(exist_ok=True)
    env=Twin(folder)
    try:
        for init in range(30):
            p=out/f'base_{init:02d}.npz'
            if p.exists():continue
            images=[];labels=[];rng=np.random.default_rng(1993+init)
            for rep in range(4):
                env.reset_layout(init,rep)
                env.move(env.nominal+[0,0,[.26,.14,.08,.025][rep]],-1,36)
                joints=[env.objects[name].joints[0] for name in MUGS]
                bases=[env.sim.data.get_joint_qpos(j).copy() for j in joints]
                for j in range(24):
                    for n,joint in enumerate(joints):
                        q=bases[n ^ (j%2)].copy();q[:2]+=rng.uniform(-.035,.035,2)
                        env.sim.data.set_joint_qpos(joint,q)
                    env.sim.forward();env.env._update_observables(force=True)
                    env.obs=env.env.env._get_observations()
                    images.append(np.ascontiguousarray(env.obs['agentview_image'][::-1,::-1]))
                    labels.append(env.project(np.stack([env.target(x) for x in MUGS]+[env.obs['robot0_eef_pos']])))
            save_npz(p,rgb=np.stack(images),uv=np.stack(labels),init=init)
            print('landmark training',init,flush=True)
    finally:env.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
