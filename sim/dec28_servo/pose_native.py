"""Source physical supervision can reach this agent only through its learned camera/control parameters."""
import argparse,io,json,sys
from pathlib import Path
import numpy as np
import torch
import native
from adaptive import nearby
from motion_pose import flow_vector,pixels
from protocol import sha
from supervised_pose import PoseServo


ARMS=('raw_metric','raw_direct','pose_servo','motion_servo','hold','oracle')


class BothCameras(native.Vision):
    def __call__(self,frame):return {**super().__call__(frame),'camera96':pixels(native.rez(frame))}


class PoseController(PoseServo):
    def __init__(self,root):
        super().__init__(root)
        with np.load(root/'motion.npz') as f:self.flow_coef=f['coef'];self.flow_sd=f['sd']

    def select(self,arm,current,goal,remaining,previous):
        if arm!='motion_servo':return super().select(arm,current,goal,remaining,previous)
        # Same physical action model, current-jaw estimate, budget and cost as PoseServo; only camera displacement changes.
        B=self.bank;z=current['raw'];delta=(flow_vector(current['camera96'][None],goal['camera96'][None])[0]/self.flow_sd)@self.flow_coef
        ix=nearby(z,B['starts'],B['vision_inverse_sd'],self.k);effect=B['effects'][ix].mean(0);seq=self.menu[remaining];p=np.c_[np.full(len(seq),previous,int),seq[:,:-1]]
        de=np.cumsum(effect[seq,(seq==p).astype(int),:3],axis=1);jaw0=np.clip(z@B['jaw_slope']+B['jaw_bias'],*B['jaw_bounds']);j=np.full(len(seq),jaw0);js=[]
        for t in range(remaining):
            dyn=B['jaw_coeff'][(seq[:,t]==1).astype(int)];j=np.clip(dyn[:,0]*j+dyn[:,1],*B['jaw_bounds']);js.append(j-jaw0)
        pred=np.concatenate([de,np.array(js).T[:,:,None]],axis=-1);err=(pred-delta[None,None])**2;cost=err[:,-1].sum(1)+.03*err[:,:-1].sum((1,2))/max(1,remaining-1)
        return seq[np.argmin(cost)].tolist()


def run(a):
    from sim_client import Sim
    r=a.root;base=r.parent;spec=json.loads((r/'protocol.json').read_text());lock=json.loads((r/'launch.json').read_text())
    for p,d in lock['files'].items():assert sha(r/p)==d,p
    assert sha(base/'launch.json')==spec['original_runtime'];assert json.loads((r/'fit.json').read_text())['qualified'] and json.loads((r/'motion_fit.json').read_text())['qualified']
    camera=BothCameras(base,a.dino);controller=PoseController(r);sim=Sim(port=a.port,server=str(base/'server.py'),log=str(r/f'sim_{a.port}.log'));skip=set(a.skip.split(','));native.ARMS=ARMS
    try:
        with np.load(r/'prefix_commands.npz') as pre:
            for i,row in enumerate(spec['cases']):
                if i%2!=a.shard or row['key'] in skip:continue
                print(row['key'],'begin',file=sys.stderr,flush=True)
                for attempt in range(2):
                    try:blob=native.measure(sim,controller,camera,row,pre[row['key']]);break
                    except ValueError as e:native.send(str(e).encode(),dict(key=row['key'],type='mismatch',attempt=attempt));blob=None
                if blob is not None:native.send(blob,dict(key=row['key'],type='native',attempt=attempt,lock=sha(r/'launch.json')))
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','receive']);p.add_argument('root',type=Path);p.add_argument('--dino',type=Path);p.add_argument('--port',type=int,default=21994);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');a=p.parse_args();torch.set_num_threads(1)
    if a.mode=='run':run(a)
    else:native.receive(a.root)
