"""Execute every tick with the released motor and the source-frozen geometric clock."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import torch

from camera import Camera
from path_model import PathClock, SEEDS, sha
from live import execute
from natural import Sim, case_name

class Reader:
    def __init__(self, root):
        self.camera=Camera()
        self.lock=json.loads((root/'fit_lock.json').read_text())
        self.networks={}
        for name in ('geometry','direct'):
            nets=[]
            for seed in SEEDS:
                f=root/'models'/f'full_{name}_{seed}_ordered1.pt'
                if sha(f)!=self.lock['weights'][f.name]:raise ValueError(f)
                ck=torch.load(f,weights_only=True,map_location='cpu')
                net=PathClock(len(ck['cm'])).eval();net.load_state_dict(ck['weights'])
                nets.append((net,ck))
            self.networks[name]=nets

    def on_issue(self,result):
        pass

    @torch.no_grad()
    def score(self,images,robot,actions,plan,instruction,method):
        x,c=self.camera.prefix(list(images),list(robot),list(actions),plan,instruction)
        x=torch.from_numpy(x)[None];c=torch.from_numpy(c)[None]
        scores=[net(((x-ck['mu'])/ck['sd']).clamp(-12,12),((c-ck['cm'])/ck['cs']).clamp(-12,12),method)[0].item()
                for net,ck in self.networks[method]]
        score=float(np.mean(scores));return score,2 if score>self.lock['threshold'][method] else 10

def run(root,socket,server):
    p=json.loads((root/'live_protocol.json').read_text())
    folder=root/'live';folder.mkdir(exist_ok=True)
    reader=Reader(root);sim=Sim(port=21819,server=str(server),log=str(root/'native_sim.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for case in p['roster']:
                for cond in p['changes']:
                    for mode in p['variants']:
                        execute(folder/(case_name(case)+'_'+cond+'_'+mode+'.npz'),case,mode,cond,sim,conn,reader)
            conn.send(None)
    finally:sim.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('socket');p.add_argument('server',type=Path)
    a=p.parse_args();torch.set_num_threads(2);run(a.root,a.socket,a.server)
