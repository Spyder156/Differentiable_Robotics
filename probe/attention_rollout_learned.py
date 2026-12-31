"""Deploy a terminal-return-trained geometry or direct ensemble at the same hard query budget."""
import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import torch
from attention_rollout_native import atomic_npz,rollout
from attention_rollout_secondary import Sensors
from attention_credit_live import CreditSelector
from attention_motor import Refiner
from sim_client import Sim


class Current:
    def __init__(self,method,env,motor):
        self.method=method;self.env=env;self.motor=motor;self.prices=method.prices;self.calls=[]
    def score(self,z,h,robot,held,tick,age):
        self.calls.append(tick);x=self.env.current()
        return self.method.score9(self.motor,x['rgb9'],x['q9'],x['prev9'],robot,held)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--port',type=int,required=True)
    a=p.parse_args();root=a.root;spec=json.loads(a.jobs.read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==spec['producer']
    motor=Refiner.load(root/'models/two_11.pt','cpu')
    methods={k:CreditSelector(motor,root/'credit',v) for k,v in (('creditturn','trained_turn'),('creditstate','trained_state'))}
    con=Client(str(root/'pi.sock'),family='AF_UNIX')
    env=Sensors(Sim(a.port+a.index,venv='/opt/aktok_recovery_sim/venv/bin/python',
                    server=str(root/'code/sim_checked.py'),log=str(root/f'engine_{a.port+a.index}.log')))
    try:
        for ix,j in enumerate(spec['jobs']):
            if ix%a.width!=a.index:continue
            c=j['case'];arm=j['arm'];dest=root/'outputs'/spec['group']/(c['id']+'__'+arm+'.npz')
            if dest.exists():continue
            ctrl=Current(methods[arm.split('_')[0]],env,motor)
            rec,_=rollout(env,con,c,arm,motor,1,10,'live',ctrl)
            np.testing.assert_array_equal(ctrl.calls,rec['inspect_ticks'])
            rec.update(model='two_11',model_sha=spec['model_sha']['two_11'],depth=1,cadence=10,
                       protocol=spec['protocol'],sim_code_sha=spec['producer'],base_driver=spec['base_driver'],
                       aligned_stereo_times=5*len(ctrl.calls),three_seed_temporal_windows=9*len(ctrl.calls))
            atomic_npz(dest,rec)
            print(c['id'],arm,'complete',flush=True)
    finally:con.close();env.close()


if __name__=='__main__':main()
