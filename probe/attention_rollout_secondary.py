"""Physically execute separately locked selectors on the same primary live motor and calendar."""
import argparse
from collections import deque
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import sys

import numpy as np
from attention_rollout_native import atomic_npz, rollout
from foundation_data import history
from sim_client import Sim


class Sensors:
    def __init__(self,env):
        self.env=env
        self.views=deque(maxlen=9)
        self.states=deque(maxlen=9)
        self.previous=deque(maxlen=9)
        self.instruction=None

    def __getattr__(self,name):
        return getattr(self.env,name)

    def append(self,obs,previous):
        self.views.append((obs['img'],obs['wrist']))
        self.states.append(obs['state'].copy())
        self.previous.append(np.array(previous,copy=True))
        return obs

    def fresh_reset(self,*args):
        self.views.clear();self.states.clear();self.previous.clear()
        obs=self.env.fresh_reset(*args)
        self.instruction=obs['task']
        return self.append(obs,np.zeros(7,'f'))

    def step(self,action):
        return self.append(self.env.step(action),action)

    def current(self):
        def pad(x):
            return [x[0]]*(9-len(x))+list(x)
        q9=np.stack(pad(self.states))
        rgb9,_=history(pad(self.views),q9)
        return dict(rgb9=rgb9,rgb5=rgb9[::2],q9=q9,prev9=np.stack(pad(self.previous)),
                    instruction=self.instruction)


class Rolling:
    def __init__(self,selector,env,motor):
        self.selector=selector
        self.env=env
        self.motor=motor
        self.prices=selector.prices
        self.calls=[]

    def score(self,z,h,robot,held,tick,age):
        self.calls.append(tick)
        sensors=self.env.current()
        return self.selector.score5(self.motor,sensors['rgb5'],z,h,robot,held,tick,age)


def main():
    import torch
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--jobs',type=Path,required=True)
    ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--width',type=int,default=1)
    ap.add_argument('--port',type=int,required=True)
    args=ap.parse_args();root=args.root;spec=json.loads(args.jobs.read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==spec['producer']
    from attention_motor import Refiner
    from common_runtime import RollingSelector
    refiner=Refiner.load(root/'models/two_11.pt','cpu')
    selects={tag:RollingSelector(root/'selector/selector_weights.npz',root/'selector/time_weights.npz',kind)
             for tag,kind in [('rollingturn','common_turn'),('rollinglatest','paid_latest')]}
    env=Sensors(Sim(args.port+args.index,venv='/opt/aktok_recovery_sim/venv/bin/python',
                    server=str(root/'code/sim_checked.py'),log=str(root/f'engine_{args.port+args.index}.log')))
    con=Client(str(root/'pi.sock'),family='AF_UNIX')
    try:
        for idx,j in enumerate(spec['jobs']):
            if idx%args.width!=args.index:continue
            case=j['case'];arm=j['arm'];path=root/'outputs'/spec['group']/(case['id']+'__'+arm+'.npz')
            if path.exists():continue
            tag=arm.split('_')[0]
            selector=Rolling(selects[tag],env,refiner)
            rec,_=rollout(env,con,case,arm,refiner,1,10,'live',selector)
            np.testing.assert_array_equal(selector.calls,rec['inspect_ticks'])
            rec.update(model='two_11',model_sha=spec['model_sha']['two_11'],depth=1,cadence=10,
                       protocol=spec['protocol'],sim_code_sha=spec['producer'],base_driver=spec['base_driver'],
                       extra_window_batches=len(selector.calls),extra_encoded_windows=3*len(selector.calls))
            atomic_npz(path,rec)
            print(case['id'],arm,'complete',flush=True)
    finally:
        con.close();env.close()


if __name__=='__main__':
    main()
