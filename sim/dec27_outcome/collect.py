"""Record physical mug elevations, camera and proprioception for two real grasp attempts."""
import argparse
from pathlib import Path
import numpy as np
from twin import Twin, MUGS

class Instrument(Twin):
    def step(self, action):
        super().step(action)
        if getattr(self, 'sampling', False):
            self.tick += 1
            if self.tick % 2 == 0:
                self.samples.append((self.tick, self.obs['agentview_image'][::-1,::-1].copy(),
                    self.state(), action.copy(), [self.body_pose(n)[0][2] for n in MUGS],
                    [self.env.env._check_grasp(self.env.robots[0].gripper,self.objects[n]) for n in MUGS]))

    def episode(self, group, rep, scenario):
        self.sampling=False
        self.reset_layout(group,rep)
        base=np.array([self.body_pose(n)[0][2] for n in MUGS])
        self.samples=[]; self.tick=0; self.sampling=True
        for attempt in range(2):
            point=self.target(self.nominal_name).copy()
            miss=(scenario==2 or scenario==1 and attempt==0)
            if miss:point[0]+=.078
            self.approach(point)
            self.move(point+[0,0,.16],1,18)
            if attempt==0:
                self.move(point+[0,0,.006],1,14)
                self.move(point+[0,0,.006],-1,10)
                self.move(point+[0,0,.15],-1,16)
        self.sampling=False
        tick,rgb,q,act,z,contact=map(np.asarray,zip(*self.samples))
        return dict(tick=tick,rgb=rgb,q=q,prev=act.astype('f'),height=(z-base).astype('f'),
                    contact=contact,group=group,rep=rep,scenario=scenario)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('identity',type=Path);p.add_argument('out',type=Path)
    p.add_argument('shard',type=int);p.add_argument('shards',type=int);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);env=Instrument(a.identity)
    try:
        for group in [*range(12),*range(30,34),*range(38,46)]:
            for rep in range(4):
                if group<12 and rep==3:continue
                for s in range(3):
                    if (group*12+rep*3+s)%a.shards!=a.shard:continue
                    dst=a.out/f'g{group:02}_r{rep}_s{s}.npz'
                    if dst.exists():continue
                    row=env.episode(group,rep,s)
                    with dst.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**row)
                    dst.with_suffix('.part').replace(dst)
                    print(dst.name,flush=True)
    finally:env.env.close()
