"""Deploy the original frozen 9,600-update policy's unmodified public API on every held start."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from native_run import Episode,ROOT,atomic_json,digest
from native_env import Language,NativeEnvironment
from pixel_actor import PixelPolicy

class ActualParent:
    def __init__(self,path):self.path=path;self.policy=PixelPolicy.load(path,'cuda');self.identity=digest(path)
    def get(self,job):self.policy.reset();self.token=None;return self,self.identity
    def observe(self,e):
        t=e.t;o=e.obs;self.pending=self.policy.step(o['img'],o['wrist'],o['state'],e.prev,e.lang,t)
        return torch.as_tensor(self.pending[1]['state'])
    def step_base(self,ignored,t):
        a,q=self.pending;self.pending=None
        if q['start']:self.token=q['state'].copy()
        return a,dict(start=q['start'],age=q['age'],plan=q['proposal'],token=self.token,observed=q['state'],score=None)

def main(args):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');n=ROOT/'native';job=json.loads((n/'supplement.json').read_text())['variants'][0];cases={c['id']:c for c in json.loads((n/'roster.json').read_text())['nominal']};actor=ActualParent(n/'models/fixed_11_9600.pt');lang=Language(n/'inputs');env=NativeEnvironment(args.port)
    try:
        for cid in job['cases'][args.slot::args.n]:
            path=n/'trials'/job['tag']/(cid+'.npz');receipt=n/'digests'/job['tag']/(cid+'.json')
            if path.exists():
                if not receipt.exists():atomic_json(receipt,dict(sha256=digest(path),bytes=path.stat().st_size))
                continue
            c=cases[cid];obs=env.reset(c['suite'],c['task'],c['layout']);e=Episode(job,c,env,lang,actor,obs)
            while e.t<e.cap and not e.obs.get('done'):
                e.record_observation();h=actor.observe(e);a=e.step(h);e.obs=env.step(a)
            e.finish();print(cid,'archived',flush=True)
    finally:env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--slot',type=int,required=True);p.add_argument('--n',type=int,required=True);p.add_argument('--port',type=int,required=True);main(p.parse_args())
