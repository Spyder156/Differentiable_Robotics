"""Real two-view public validation frames at 256px, synchronized single-policy timings."""
from pathlib import Path
import io,json,time
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from network import NativePolicy
from data import dump,sha
def read(r):
    d=json.loads((r/'data.json').read_text());rows=sorted((x for x in d['rows'] if x['split']=='validation'),key=lambda x:x['id'])
    for x in rows:
        k=x['id'];p=r/'source/parquet'/f'{k:06d}.parquet';tab=pq.read_table(p,columns=['state','image','wrist_image']).to_pydict()
        if len(tab['state'])<120:continue
        goal=next(n for n,v in d['goals'].items() if v==x['task'])
        ims=[np.stack([np.asarray(Image.open(io.BytesIO(m['bytes'])).convert('RGB')) for m in tab[c][:120]]) for c in ('image','wrist_image')]
        return k,goal,np.asarray(tab['state'][:120],np.float32),ims,sha(p)
def bench(r):
    eid,goal,q,ims,source=read(r);rows={};stock_actions={}
    for label,mode,clock,paced in [('stock_eager','stock','fixed',False),('stock_deferred_sensor','stock','fixed',True),('mixed','mixed','fixed',False),('turn','turn','turn',False)]:
        p=r/'models'/f'{mode}_11_24000.pt';policy=NativePolicy(p,schedule=clock)
        for t in range(20):policy.step(ims[0][t],ims[1][t],q[t],goal)
        torch.cuda.synchronize();policy.reset(0);times=[];la=[];acts=[]
        for t in range(len(q)):
            at=time.perf_counter_ns()
            if paced and t%10:
                a=stock_actions['open'][t//10][t%10].copy()
                policy.tick+=1;opened=False
            else:
                a,info=policy.step(ims[0][t],ims[1][t],q[t],goal);opened=info['start']
                if paced:
                    # NativePolicy's actual new plan, normalized to native OSC once at the opening.
                    ready=(policy.plan*policy.net.astd+policy.net.am).clamp(-1,1).cpu().numpy();ready[:,-1]=np.where(ready[:,-1]>0,1.,-1.)
                    stock_actions.setdefault('open',{})[t//10]=ready
            torch.cuda.synchronize();times.append((time.perf_counter_ns()-at)*1e-6);la.append(opened);acts.append(a)
        if mode=='stock':stock_actions[label]=np.stack(acts)
        rows[label]=dict(controls=len(q),camera_pairs=(sum(la) if paced else len(q)),ordered_motor_calls=sum(la),median_ms=float(np.median(times)),mean_ms=float(np.mean(times)),p95_ms=float(np.quantile(times,.95)),per_control_ms=times,launch=np.flatnonzero(la).tolist())
    err=float(np.max(np.abs(stock_actions['stock_eager']-stock_actions['stock_deferred_sensor'])))
    assert err<2e-6
    dump(r/'parity/latency.json',dict(ordered_control_parity=err,source_episode=eid,source_sha256=source,original_resolution=list(ims[0].shape[1:]),device=torch.cuda.get_device_name(),profiles=rows,simulator_seconds_excluded=True))
if __name__=='__main__':
    import sys
    r=Path('/workspace/stock_act_pair');torch.set_num_threads(1)
    while not all((r/f'extra_{i}.ready').exists() for i in range(4)) or not (r/'replication.ready').exists():time.sleep(10)
    while (r/'native/turn_11_24000_neutral').exists() and len(list((r/'native/turn_11_24000_neutral').glob('*.json')))<16:time.sleep(5)
    bench(r)
