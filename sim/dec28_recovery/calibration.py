"""Render static table calibration views plus varied robot occlusion, without test groups."""
import sys
from pathlib import Path
import numpy as np
from world import World,MUGS,PLATE
def main():
    root=Path(sys.argv[1]);shard=int(sys.argv[2]);nshard=int(sys.argv[3]);env=World(root/'source')
    folder=root/'calibration';folder.mkdir(exist_ok=True)
    try:
        for group in [*range(20),*range(30,36)]:
            if group%nshard!=shard:continue
            p=folder/f'g{group:02}.npz'
            if p.exists():continue
            rng=np.random.default_rng(98211+group);out=[[],[],[]]
            for rep in range(4):
                env.reset_layout(group,rep)
                names=[*MUGS,PLATE];qs=[env.sim.data.get_joint_qpos(env.joint(n)).copy() for n in names]
                aim=env.nominal+np.r_[rng.uniform(-.03,.03,2),rng.choice([.025,.09,.17,.23])]
                env.move(aim,-1,32)
                for j in range(36):
                    for i,(name,base) in enumerate(zip(names,qs)):
                        # Crossed colors, table coordinates and plate shifts are independent of the instruction.
                        q=(qs[(1-i) if j%2 else i] if i<2 else base).copy()
                        q[:2]+=rng.uniform(-.046,.046,2) if i<2 else rng.uniform(-.065,.065,2)
                        if i<2:
                            # Vary yaw without introducing non-table grasp heights.
                            yaw=rng.uniform(-.16,.16);w,x,y,z=q[3:]
                            c,s=np.cos(yaw/2),np.sin(yaw/2)
                            q[3:]=[c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w]
                        env.sim.data.set_joint_qpos(env.joint(name),q)
                    env.refresh();xyz=env.positions()
                    for a,v in zip(out,[env.rgb(),env.project(xyz),xyz]):a.append(v)
            with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,rgb=out[0],uv=out[1],xyz=out[2],group=group)
            p.with_suffix('.part').replace(p);print('calibration',group,flush=True)
    finally:env.env.close()
if __name__=='__main__':main()
