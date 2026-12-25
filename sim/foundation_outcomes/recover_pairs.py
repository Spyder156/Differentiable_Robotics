"""Retain full applied prefix diagnostics if the frozen two-simulator collector rejects a trial."""
import argparse
import hashlib
import sys
import time
from pathlib import Path
import numpy as np
import importlib
import os
pairs=importlib.import_module(os.environ.get('AKTOK_PAIR_COLLECTOR','pairs'))


class TraceSim(pairs.Sim):
    target=None
    def fresh_reset(self,suite,task_id,init_id):
        self.trial=f'{suite}_t{task_id:02d}_i{init_id:02d}';self.actions=[];self.observed=[];self.images=[];self.wrists=[];self.done=[]
        obs=super().fresh_reset(suite,task_id,init_id)
        self.record(obs);return obs

    def record(self,obs):
        self.observed.append(obs['state'].copy());self.done.append(bool(obs.get('done',False)))
        self.last_front=obs['img'].copy();self.last_wrist=obs['wrist'].copy()
        self.images.append(hashlib.sha256(obs['img'].tobytes()).hexdigest())
        self.wrists.append(hashlib.sha256(obs['wrist'].tobytes()).hexdigest())

    def step(self,cmd):
        self.actions.append(np.array(cmd,copy=True));out=super().step(cmd);self.record(out);return out

    def close(self):
        if sys.exc_info()[0] and getattr(self,'observed',None):
            directory=self.target/'debug';directory.mkdir(exist_ok=True)
            path=directory/f'{self.trial}_{self.proc.pid}_{time.time_ns()}.npz'
            np.savez_compressed(path,q=self.observed,actions=self.actions,front=self.images,wrist=self.wrists,done=self.done,last_front=self.last_front,last_wrist=self.last_wrist,final_fingerprint=self.fingerprint())
        super().close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path)
    p.add_argument('stage',choices=['source','test']);p.add_argument('socket');p.add_argument('--port',type=int,default=17660)
    a=p.parse_args();TraceSim.target=a.root;pairs.Sim=TraceSim;pairs.run(a.root,a.official,a.stage,a.socket,a.port)
