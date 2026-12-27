"""Native prospective test of causal expected-cost training under actual stochastic timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch
from model import Segmental
from native import Runner,test


class ExecutionRunner(Runner):
    def __init__(self,model,stats,mode,*rest):
        super().__init__(model,stats,'fixed' if mode=='fixed' else model.trained_kind,*rest)
        self.sample=mode=='sample'
    def set_case(self,case):
        self.key='{suite}/{task}/{init}'.format(**case)
    def voluntary(self,p,t):
        if not self.sample:return super().voluntary(p,t)
        identity=f'execution-risk/{self.key}/{t}'.encode()
        draw=(int.from_bytes(sha256(identity).digest()[:8],'big')+.5)/2**64
        return draw<p


def register(root):
    root.mkdir(parents=True,exist_ok=True)
    trials=[dict(suite=s,task=t,init=i) for i in (9,38) for s in ('object','spatial','goal','10') for t in (2,7)]
    spec=dict(cases=trials,seeds=[11,22,33],variants=['original','full','stop'],schedules=['sample','median','fixed'],
              policy='Sample the actual trained hazard against a uniform number determined only by the fresh physical start and control tick; all motors and schedules share the same uniform stream. Every complete block contains exactly four starts. All cases evaluated separately with fresh reset.',
              primary='Same schedule and source seed: expected execution-risk versus original marginal objective; full versus detached timing gradient into visual mixer. Evaluate signed versus direct. Same-weights fixed and deterministic median are secondary.')
    p=root/'live_protocol.json';v=json.dumps(spec,indent=2)
    if p.exists() and p.read_text()!=v:raise ValueError('Native execution specification changed')
    p.write_text(v);return spec


def main(root,camera,encoder_code,server,kind):
    spec=register(root)
    if kind=='register':return
    sys.path.insert(0,str(encoder_code.resolve()));from straight_model import VisualEncoder
    from straight_runtime import VisualStream
    from native_anchor import AnchorAssets
    from sim_client import Sim
    a=AnchorAssets();proj=VisualStream(None,camera/'projections.npz')
    folder=root/('native_'+kind);folder.mkdir(exist_ok=True)
    sim=Sim(port=21874+int(kind=='signed'),server=str(server.resolve()),log=str(root/('sim_'+kind+'.log')))
    try:
        for seed in spec['seeds']:
            for variant in spec['variants']:
                name=f'{kind}_{variant}'
                location=root.parent/f'{kind}_{seed}' if variant=='original' else root/f'{name}_{seed}'
                while not location.with_suffix('.json').exists():time.sleep(8)
                ck=torch.load(location.with_suffix('.pt'),map_location='cuda',weights_only=True)
                model=Segmental(VisualEncoder(False),ck['lang_dim']).cuda().eval();model.load_state_dict(ck['weights']);model.trained_kind=kind
                for case in spec['cases']:
                    for mode in spec['schedules']:test(sim,case,folder,mode,name,seed,model,ck['stats'],a,proj,ExecutionRunner)
        (root/(kind+'.complete')).write_text('432 real controlled trials complete\n')
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','camera','encoder_code','server'):p.add_argument(n,type=Path)
    p.add_argument('kind',choices=['signed','direct','register']);a=p.parse_args();torch.set_num_threads(2);main(**vars(a))
