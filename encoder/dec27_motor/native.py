"""Run the trained matched motors with identical LIBERO assets, starts, and recorded commands."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from model import ChunkMotor,K
from train import ROOT,SEEDS,digest
import argparse
from native_anchor import AnchorAssets
from sim_client import Sim

MODES={'act':['act_fixed10','act_ensemble'],'destination':['destination_fixed10'],
       'hybrid':['hybrid_fixed10','hybrid_ensemble','hybrid_zero','hybrid_h5','hybrid_h15']}
EXTRA={'act':['act_first1'],'destination':['destination_zero'],'hybrid':['hybrid_first1','hybrid_refresh5','hybrid_refresh15']}
CASES=[(suite,task,init) for init in (23,44) for suite in ('spatial','object') for task in (0,4)]


class Policy:
    def __init__(self,net,mode):
        self.net=net;self.mode=mode;self.recent=[];self.plans=[];self.t=0;self.calls=[]

    def step(self,z,q,prev):
        t=self.t;self.t+=1;self.recent=(self.recent+[(z,q,prev)])[-6:]
        dense=self.mode.endswith('ensemble')
        interval=1 if dense or self.mode.endswith('first1') else 5 if self.mode.endswith('refresh5') else 15 if self.mode.endswith('refresh15') else 10
        if t%interval==0:
            h=5 if self.mode.endswith('_h5') else 15 if self.mode.endswith('_h15') else 10
            arr=[self.recent[0]]*(6-len(self.recent))+self.recent
            hist=[torch.stack(list(v))[None] for v in zip(*arr)]
            seq,move,_=self.net.predict(*hist,torch.tensor([h],device=z.device),zero=self.mode.endswith('_zero'))
            self.plans.append((t,seq,move,z));self.calls.append(t)
        self.plans=[x for x in self.plans if t-x[0]<K]
        start,plan,move,z0=self.plans[-1]
        if self.net.kind=='destination':
            age=torch.tensor([[t-start]],device=z.device)
            pred=self.net.feedback_action(move,z0[None],z[None,None],q[None,None],prev[None,None],age)[0,0]
        elif dense:
            # Use a structural timestamp mask; zero is a genuine predicted coordinate.
            actions=torch.stack([s[0,t-k] for k,s,_,_ in self.plans])
            weights=torch.softmax(-.01*torch.arange(len(actions),device=z.device),dim=0)
            pred=(weights[:,None]*actions).sum(0)
        else:pred=plan[0,t-start]
        return self.net.native(pred).cpu().numpy()


@torch.inference_mode()
def run(extra=False,root=ROOT,methods=None,cases=None,port=None):
    out=root/'rows';out.mkdir(exist_ok=True);assets=AnchorAssets();sims=[]
    if methods is None:methods=EXTRA if extra else MODES
    if cases is None:cases=CASES
    if port is None:port=18340 if extra else 18320
    server=str(Path(__file__).with_name('sim_server.py'))
    try:
        for i in range(4):
            sims.append(Sim(port=port+i,server=server,log=str(root/f'sim{port+i}.log')))
        with ThreadPoolExecutor(4) as pool:
            for seed in SEEDS:
                for kind,modes in methods.items():
                    base=root/'models'/f'{kind}_{seed}';receipt=base.with_suffix('.json')
                    while not receipt.exists():time.sleep(8)
                    lock=json.loads(receipt.read_text());weight=base.with_suffix('.pt')
                    if digest(weight)!=lock['model'] or digest(Path(__file__).with_name('model.py'))!=lock['source']:raise ValueError('Checkpoint identity')
                    net=ChunkMotor(lock['kind']).cuda().eval();net.load_state_dict(torch.load(weight,weights_only=True))
                    for mode in modes:
                        for first in range(0,len(cases),4):
                            wave=cases[first:first+4]
                            rows=[c for c in wave if not (out/f'{mode}_{seed}_{c[0]}_{c[1]}_{c[2]}.npz').exists()]
                            if not rows:continue
                            obs=list(pool.map(lambda item:sims[item[0]].fresh_reset(*item[1]),enumerate(rows)))
                            states=[assets.state(assets.task_id(v['task'])) for v in obs]
                            initial=[sims[j].fingerprint() for j in range(len(obs))]
                            camera=[__import__('hashlib').sha256(v['img'].tobytes()+v['state'].tobytes()).hexdigest() for v in obs]
                            policies=[Policy(net,mode) for v in obs];record=[dict(actions=[],q=[],rgb=[],times=[]) for v in obs];active=list(range(len(obs)))
                            for t in range(max(v['max_steps'] for v in obs)):
                                actions=[]
                                for j in active:
                                    v=obs[j];r=record[j];z=states[j].observe(assets.vision_batch([v['img']])[0]).reshape(256)
                                    q=torch.as_tensor(v['state'],device='cuda',dtype=torch.float32);prev=r['actions'][-1] if t else np.zeros(7,np.float32)
                                    a=policies[j].step(z,q,torch.as_tensor(prev,device='cuda'));r['actions'].append(a);r['q'].append(v['state'])
                                    if t%16==0:r['rgb'].append(v['img'][::2,::2].copy());r['times'].append(t)
                                    actions.append(a)
                                replies=list(pool.map(lambda x:sims[x[0]].step(x[1]),zip(active,actions)))
                                pending=[]
                                for j,reply in zip(active,replies):
                                    obs[j].update(reply);r=record[j]
                                    if not reply['done'] and t+1<obs[j]['max_steps']:pending.append(j);continue
                                    r['rgb'].append(reply['img'][::2,::2].copy());r['times'].append(t+1)
                                    suite,tid,init=rows[j];dest=out/f'{mode}_{seed}_{suite}_{tid}_{init}.npz'
                                    with dest.with_suffix('.part').open('wb') as f:
                                        np.savez_compressed(f,**r,calls=policies[j].calls,seed=seed,mode=mode,suite=suite,task=tid,init=init,start_digest=initial[j],camera_digest=camera[j],success=reply['success'],model_sha256=lock['model'],steps=t+1)
                                    dest.with_suffix('.part').replace(dest)
                                active=pending
                                if not active:break
                            print(mode,seed,rows,flush=True)
    finally:
        for s in sims:s.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--extra',action='store_true');run(parser.parse_args().extra)
