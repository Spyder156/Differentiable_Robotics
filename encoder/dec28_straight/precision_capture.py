"""Independent common-prefix renewals for the visual inference precision study."""
import argparse
import hashlib
import io
import json
import struct
import sys
from itertools import product
from pathlib import Path
import numpy as np
from counterfactual_capture import ACTIONS,receive,rez


def protocol(base):
    demos=sorted(json.loads((base/'design.json').read_text())['splits']['train'],key=lambda r:r['id'])
    rng=np.random.default_rng(744928);rows=[]
    for suite,task,init in product(('spatial','object','goal','10'),(1,3,5,7,9),(10,42)):
        donor=demos[int(rng.integers(len(demos)))];n=int(rng.integers(16,49))
        rows.append(dict(suite=suite,task=task,init=init,key=f'precision_{suite}_{task:02d}_{init:02d}',
                    donor=donor['file'],history_count=n))
    return dict(rows=rows,commands=ACTIONS.tolist(),frames='All eight real native observations for each of seven physical commands from a fingerprint-verified common prefix. Source donor prefix; four terminal zero open commands.',
       primary='Previously unobserved 40 starting cells, 30 familiar / ten excluded instruction cells. All seven native endpoint goals. Fit an action-conditioned nearest source effect world on 240 existing source starts, select K on 60 validation starts. Full FP32 vs native BF16 same v1c weights; independently calibrated worlds and same-readout inference precision swaps. Primary native mm error and exact choice. Source-trained balanced inverse-action linear readout is separate.',
       secondary='Both half/end horizons, FP32 vs BF16 backbone or heads vs isolated post-hoc storage, raw DINO comparator, retained scene/trajectory rank and turn on all native eight-step manipulations. Matched conditional task intervals; previous-day comparison and static translation assay inspected, fresh physics and these outcomes unseen. CUDA latency after other vision fits complete. No new pod.')
    

def generate(base,plan,server,port,log,skip):
    from sim_client import Sim
    s=Sim(port=port,server=str(server),log=str(log))
    try:
        for r in plan['rows']:
            if r['key'] in skip:continue
            with np.load(base/'episodes'/r['donor']) as d:prefix=list(d['a'][:r['history_count']])+[ACTIONS[0]]*4
            ref=None;ends=[];states=[]
            for command in ACTIONS:
                s.fresh_reset(r['suite'],r['task'],r['init']);initial=s.fingerprint();h=[];q=[]
                for t,a in enumerate(prefix):
                    obs=s.step(a)
                    if len(prefix)-t-1 in (0,4,8,12):h.append(rez(obs['img']));q.append(obs['state'])
                h=np.stack(h);q=np.stack(q);fork=s.fingerprint()
                if ref is None:ref=(initial,fork,h,q)
                assert (initial,fork)==ref[:2] and np.array_equal(h,ref[2]) and np.array_equal(q,ref[3])
                imgs=[];postures=[]
                for _ in range(8):
                    obs=s.step(command);imgs.append(rez(obs['img']));postures.append(obs['state'])
                ends.append(imgs);states.append(postures)
            mem=io.BytesIO();np.savez_compressed(mem,history=ref[2],history_q=ref[3],rgb=np.stack(ends),q=np.stack(states),actions=ACTIONS,initial=ref[0],fork=ref[1])
            payload=mem.getvalue();m=json.dumps(dict(key=r['key'],length=len(payload),sha=hashlib.sha256(payload).hexdigest())).encode()
            stream=sys.stdout.buffer;stream.write(struct.pack('!I',len(m)));stream.write(m);stream.write(payload);stream.flush()
    finally:s.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','produce','receive']);p.add_argument('folder',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--server',type=Path);p.add_argument('--log',type=Path);p.add_argument('--port',type=int,default=17994);p.add_argument('--skip',default='');a=p.parse_args()
    if a.mode=='plan':print(json.dumps(protocol(a.folder),indent=2))
    elif a.mode=='receive':receive(a.folder)
    else:generate(a.folder,json.loads(a.plan.read_text()),a.server,a.port,a.log,set(a.skip.split(',')))

