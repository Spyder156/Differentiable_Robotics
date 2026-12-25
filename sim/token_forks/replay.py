"""Independently repeat each held-out discordant fork with two identical clocks per branch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from collect import schedule
from native_anchor import AnchorAssets
from sim_client import Sim


@torch.inference_mode()
def run(source,out,port):
    out.mkdir(parents=True,exist_ok=True);assets=AnchorAssets()
    bank=[]
    for p in sorted((source/'results').glob('*.npz')):
        with np.load(p) as z:
            if str(z['split'])!='test':continue
            bank.append(dict(key=p.stem,suite=str(z['suite']),task=int(z['task']),init=int(z['init']),
                 fork=int(z['fork']),digest=str(z['digest']),won=z['success'].tolist()))
    if len(bank)!=60:raise ValueError('Expected all gate-held-out original interventions')
    discordant=[r for r in bank if r['won'][0]!=r['won'][1]]
    others=sorted((r for r in bank if r['won'][0]==r['won'][1]),key=lambda r:hashlib.sha256(r['key'].encode()).digest())
    cases=discordant+others[:len(discordant)]
    spec=dict(cases=cases,rule='All discordant cases, and the same count of concordant cases ordered by SHA256 of their identifiers',
              sources={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ('collect.py','replay.py','native_anchor.py','sim_server.py')})
    specpath=out/'protocol.json';encoded=json.dumps(spec,sort_keys=True)
    if specpath.exists() and specpath.read_text()!=encoded:raise ValueError('Replicate protocol changed')
    specpath.write_text(encoded)
    sims=[]
    try:
        for i in range(2):
            sims.append(Sim(port=port+i,server=str(Path(__file__).parent/'sim_server.py'),log=str(out/f'engine{i}.log')))
        results=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for case in cases:
                key=case['key'];evidence=[]
                for arm,early in enumerate((True,False)):
                    obs=list(pool.map(lambda s:s.fresh_reset(case['suite'],case['task'],case['init']),sims))
                    actors=[assets.state(assets.task_id(x['task'])) for x in obs]
                    fork_equal=None;observations_equal=True;action_max=0.;won=[False,False];length=[0,0]
                    active=[0,1]
                    for t in range(obs[0]['max_steps']):
                        actions=[]
                        for j in active:
                            r=obs[j];actors[j].observe(assets.vision_batch([r['img']])[0])
                            a,_=actors[j].command(schedule_length=schedule(t,case['fork'],early))
                            actions.append(assets.native_action(a))
                        if len(active)==2:
                            observations_equal&=np.array_equal(obs[0]['img'],obs[1]['img']) and np.array_equal(obs[0]['state'],obs[1]['state'])
                            action_max=max(action_max,float(abs(actions[0]-actions[1]).max()))
                        if t==case['fork']:
                            fingerprints=list(pool.map(lambda s:s.fingerprint(),sims))
                            fork_equal=all(d==case['digest'] for d in fingerprints)
                        replies=list(pool.map(lambda x:sims[x[0]].step(x[1]),zip(active,actions)));pending=[]
                        for j,r in zip(active,replies):
                            obs[j].update(r);won[j]=bool(r['success']);length[j]+=1
                            if not r['done']:pending.append(j)
                        active=pending
                        if not active:break
                    terminal_equal=np.array_equal(obs[0]['img'],obs[1]['img'])
                    evidence.append(dict(early=early,expected=case['won'][arm],observed=won,length=length,
                        original_fork_equal=fork_equal,identical_observation_trajectory=bool(observations_equal and terminal_equal),
                        largest_action_difference=action_max))
                results.append(dict(key=key,discordant=case['won'][0]!=case['won'][1],replicates=evidence))
                tmp=out/'replay.part';tmp.write_text(json.dumps(results,indent=2));tmp.replace(out/'replay.json')
                print(key,'completed',len(results),flush=True)
    finally:
        for sim in sims:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--port',type=int,default=17530)
    a=p.parse_args();run(a.source,a.out,a.port)
