"""Independently recapture actual midpoint observations and verify original native endpoints."""
import argparse,hashlib,io,json,struct,sys
from pathlib import Path
import numpy as np
from counterfactual_capture import ACTIONS,rez,receive


def hsh(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def references(root):
    plan=json.loads((root/'protocol.json').read_text());refs={}
    for r in plan['items']:
        with np.load(root/'scenes'/(r['key']+'.npz')) as f:
            refs[r['key']]=dict(initial=str(f['initial_fingerprint']),fork=str(f['fork_fingerprint']),history=hsh(f['history']),history_q=hsh(f['history_q']),ends={str(k):[hsh(f['endpoints'][k]),hsh(f['state'][k])] for k in range(49) if k%7 in (0,6)})
    return refs


def collect(base,server,port,shard,shards,seen,logfile,protocol,refsfile):
    from sim_client import Sim
    items=json.loads(protocol.read_text())['items'];refs=json.loads(refsfile.read_text());sim=Sim(port=port,server=str(server),log=str(logfile))
    try:
        for i,r in enumerate(items):
            if i%shards!=shard or r['key'] in seen:continue
            ref=refs[r['key']]
            with np.load(base/'episodes'/r['donor']) as f:prefix=list(f['a'][:r['history_count']])+[ACTIONS[0]]*4
            mids=[];posture=[];checked=[]
            for j in range(7):
                before=None
                for k in [0,6]:
                    sim.fresh_reset('10',r['task'],r['init']);assert sim.fingerprint()==ref['initial']
                    hist=[];hq=[]
                    for t,u in enumerate(prefix):
                        obs=sim.step(u)
                        if len(prefix)-1-t in [0,4,8,12]:hist.append(rez(obs['img']));hq.append(obs['state'])
                    assert sim.fingerprint()==ref['fork'] and hsh(np.stack(hist))==ref['history'] and hsh(np.stack(hq))==ref['history_q']
                    for _ in range(4):obs=sim.step(ACTIONS[j])
                    mid=rez(obs['img']);q=obs['state'].copy();finger=sim.fingerprint()
                    if before is None:before=(mid,q,finger)
                    elif not(np.array_equal(mid,before[0]) and np.array_equal(q,before[1]) and finger==before[2]):raise RuntimeError(r['key']+' midpoint mismatch')
                    for _ in range(4):obs=sim.step(ACTIONS[k])
                    endpoint=7*j+k;actual=[hsh(rez(obs['img'])),hsh(obs['state'])]
                    if actual!=ref['ends'][str(endpoint)]:raise RuntimeError(f'Endpoint mismatch {r["key"]}:{endpoint}')
                    checked.append(endpoint)
                mids.append(before[0]);posture.append(before[1])
            buf=io.BytesIO();np.savez_compressed(buf,rgb=np.stack(mids),q=np.stack(posture),verified_endpoints=np.asarray(checked),initial=ref['initial'],fork=ref['fork']);b=buf.getvalue()
            meta=json.dumps(dict(key=r['key'],length=len(b),sha=hashlib.sha256(b).hexdigest())).encode()
            stream=sys.stdout.buffer;stream.write(struct.pack('!I',len(meta)));stream.write(meta);stream.write(b);stream.flush()
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['refs','produce','receive']);p.add_argument('base',type=Path);p.add_argument('--server',type=Path);p.add_argument('--log',type=Path);p.add_argument('--port',type=int);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--seen',default='');p.add_argument('--protocol',type=Path);p.add_argument('--refs',type=Path);a=p.parse_args()
    if a.mode=='refs':print(json.dumps(references(a.base),indent=2))
    if a.mode=='receive':receive(a.base)
    if a.mode=='produce':collect(a.base,a.server,a.port,a.shard,a.shards,set(a.seen.split(',')),a.log,a.protocol,a.refs)

