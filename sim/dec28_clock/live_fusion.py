"""Test inside-plan and after-observation geometry jointly at native control time."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import torch
from fusion import trace
from live import OnlineClock,execute
from natural import Sim,case_name
from read_returns import Mixer


class FusedClock(OnlineClock):
    def __init__(self,root):
        super().__init__(root)
        d=json.loads((root/'fusion.json').read_text())
        self.prior=d['plan_ridge'];self.prior_threshold=d['thresholds']['plan_only']
        for kind in ('signed','direct'):
            name='fusion_'+kind;heads=[]
            for seed in (11,22,33):
                p=torch.load(root/'fusion_mixers'/f'straight_{kind}_{seed}.pt',map_location='cuda',weights_only=True)
                m=Mixer(p['width'],p['context']).cuda().eval();m.load_state_dict(p['state']);heads.append((m,p))
            self.ensembles[name]=heads;self.threshold['straight_'+name]=d['thresholds'][name]

    def on_issue(self,result):
        self.trace=trace(result['profile'],result['k'],result['motion'])

    def context(self,text,plan,method):
        if method.startswith('fusion_'):text=torch.cat((text,torch.as_tensor(self.trace,device=text.device)))
        return super().context(text,plan,method)

    def score(self,images,robot,actions,plan,instruction,method):
        if method=='plan_only':
            p=np.r_[1.,(self.trace-np.asarray(self.prior['mean']))/np.asarray(self.prior['sd'])]
            s=float(p@self.prior['weight']);return s,(2 if s>self.prior_threshold else 10)
        return super().score(images,robot,actions,plan,instruction,method)


def register(root):
    starts=[dict(suite=s,task=t,init=i) for i in (23,36) for s in ('object','spatial') for t in (6,9)]
    spec=dict(cases=starts,modes=['plan_only','signed','direct','fusion_signed','fusion_direct','fixed6'],conditions=['none','shift'],
              comparison='Same true native 12-tick / two-query schedule. Every adaptive reader chooses either 2 or 10 at age two. The prior-only reader sees only the existing proposal; sight-only readers use history, goal, robot and issued commands; fused readers also see the geometry of the denoising path that generated the active commands. Thresholds and weights from source forks only.',
              primary='Paired fused vs observation-only, separately for matched signed and direct heads. Secondary fused signed vs fused direct and issued-plan-only. All new initial states before observing any held-out decision returns.')
    p=root/'fusion_live_protocol.json';v=json.dumps(spec,indent=2)
    if p.exists() and p.read_text()!=v:raise ValueError('Fused native protocol changed')
    p.write_text(v);return spec


def main(root,socket,server):
    spec=register(root)
    if socket=='register':return
    reader=FusedClock(root);folder=root/'fusion_live';folder.mkdir(exist_ok=True)
    sim=Sim(port=21664,server=str(server),log=str(root/'fusion_live_sim.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for case in spec['cases']:
                for cond in spec['conditions']:
                    for mode in spec['modes']:
                        execute(folder/(case_name(case)+'_'+cond+'_'+mode+'.npz'),case,mode,cond,sim,conn,reader)
            conn.send(None)
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('socket');p.add_argument('server',type=Path)
    a=p.parse_args();main(a.root.resolve(),a.socket,a.server.resolve())
