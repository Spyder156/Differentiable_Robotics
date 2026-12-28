"""Aggregate camera/landmark supervision on induced source-policy trajectories."""
from multiprocessing.connection import Client
from pathlib import Path
import sys
import numpy as np
from world import World,MUGS,PLATE
from actor import Actor
def collect(root,shard,total):
    env=World(root/'source');cam=Client('/tmp/dec28_recovery_vision.sock',family='AF_UNIX')
    actor=Actor(root,'affine',cam);out=root/'dagger';out.mkdir(exist_ok=True)
    try:
        for g in [*range(16),32,33,34,35]:
            if g%total!=shard:continue
            path=out/f'g{g:02}.npz'
            if path.exists():continue
            rng=np.random.default_rng(28811+g);images=[];uv=[];positions=[]
            for rep in range(4):
                condi=['nominal','mild','large','nominal'][(rep+g)%4]
                rgb,q,a,_,_=env.prefix(g,rep,condi);goal=(g+rep//2)%2;actor.start(rgb,q[-1],a[-1],goal,True)
                for t in range(actor.duration):
                    if t==44:
                        names=MUGS
                        for name in names:
                            if not env.env.env._check_grasp(env.env.robots[0].gripper,env.objects[name]):
                                env.translate(name,rng.uniform(-.042,.042,2))
                    if t==119:env.translate(PLATE,rng.uniform(-.085,.085,2))
                    im=env.rgb();cmd=actor.step(im,env.state(),t)
                    if t%3==0:
                        xyz=env.positions();images.append(im);uv.append(env.project(xyz));positions.append(xyz)
                    env.step(cmd)
            with path.with_suffix('.part').open('wb')as f:np.savez_compressed(f,rgb=images,uv=uv,xyz=positions)
            path.with_suffix('.part').replace(path);print(g,flush=True)
    finally:env.env.close();cam.close()
if __name__=='__main__':collect(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
