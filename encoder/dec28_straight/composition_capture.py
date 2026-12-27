"""Register and stream all 49 two-command outcomes on entirely new instruction/start histories."""
import argparse,hashlib,io,json,struct,sys
from pathlib import Path
from itertools import product
import numpy as np
from counterfactual_capture import ACTIONS,rez,receive


def plan(base):
    rows=sorted(json.loads((base/'design.json').read_text())['splits']['train'],key=lambda r:r['id'])
    rng=np.random.default_rng(990104);items=[]
    for task,init in product(range(10),[19,43]):
        r=rows[int(rng.integers(len(rows)))];n=int(rng.integers(16,49))
        items.append(dict(key=f'composed_10_{task:02d}_{init:02d}',task=task,init=init,donor=r['file'],history_count=n))
    return dict(items=items,actions=ACTIONS.tolist(),seed=990104,
        design='20 previously unused start histories on all ten task-held-out LIBERO-10 instructions. Same 7 commands as source, but source fit only saw the same action repeated for both 4-tick periods. Enumerate all 49 two-action native paths by exact scene replay, freeze all trainable weights before evaluating. Primary goals are all 42 distinct-command endpoint images per state; each of 49 plans is eligible. Aggregate by scene then instruction. Order errors can lead to nearly identical physics so score both exact sequence recovery and achieved position/jaw distance.',
        controls='All four source arms, all three seeds, including the unselected demo-only and fact-only controls. Uniform all-49 plan expected native error and best oracle native physical endpoint among candidates. Command semantics not revealed to the model. Primary physically close iff Euclidean EE error at most 3mm and absolute jaw error at most 5mm. Condition separately on the two oracle endpoints being more than 3mm EE or 5mm jaw apart under swapped order.',
        start_rule='Compute is reserved if the source-validation branch model reaches at least 30% correct on 7-way image goals. This is decided on source validation, before novel one-action or composition outcomes.')


def produce(base,server,port,shard,shards,seen,logfile):
    from sim_client import Sim
    spec=plan(base);sim=Sim(port=port,server=str(server),log=str(logfile))
    try:
        for i,r in enumerate(spec['items']):
            if i%shards!=shard or r['key'] in seen:continue
            with np.load(base/'episodes'/r['donor']) as f:prefix=list(f['a'][:r['history_count']])+[ACTIONS[0]]*4
            ref=None;imgs=[];states=[]
            for j,k in product(range(7),repeat=2):
                row=sim.fresh_reset('10',r['task'],r['init']);start=sim.fingerprint();hist=[];hq=[]
                for t,u in enumerate(prefix):
                    obs=sim.step(u)
                    if len(prefix)-1-t in (0,4,8,12):hist.append(rez(obs['img']));hq.append(obs['state'])
                current=sim.fingerprint();hist=np.stack(hist);hq=np.stack(hq)
                if ref is None:ref=(start,current,hist,hq)
                if (start,current)!=ref[:2] or not np.array_equal(ref[2],hist) or not np.array_equal(ref[3],hq):raise RuntimeError(r['key']+' native prefix mismatch')
                for act in [ACTIONS[j]]*4+[ACTIONS[k]]*4:obs=sim.step(act)
                imgs.append(rez(obs['img']));states.append(obs['state'])
            buf=io.BytesIO();np.savez_compressed(buf,history=ref[2],history_q=ref[3],history_actions=np.asarray(prefix[-12:]),endpoints=np.stack(imgs),state=np.stack(states),initial_fingerprint=ref[0],fork_fingerprint=ref[1],actions=ACTIONS)
            b=buf.getvalue();meta=json.dumps(dict(key=r['key'],length=len(b),sha=hashlib.sha256(b).hexdigest())).encode();s=sys.stdout.buffer
            s.write(struct.pack('!I',len(meta)));s.write(meta);s.write(b);s.flush()
    finally:sim.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','produce','receive']);p.add_argument('base',type=Path)
    p.add_argument('--server',type=Path);p.add_argument('--log',type=Path);p.add_argument('--port',type=int);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--seen',default='');a=p.parse_args()
    if a.mode=='register':print(json.dumps(plan(a.base),indent=2))
    if a.mode=='receive':receive(a.base)
    if a.mode=='produce':produce(a.base,a.server,a.port,a.shard,a.shards,set(a.seen.split(',')),a.log)

