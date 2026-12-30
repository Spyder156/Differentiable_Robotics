"""Calibrate a scalar per actor using only separately executed native source query counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from availability import capacity
from pixel_actor import PixelPolicy
from pixel_bridge import FreePolicy, Language
from runner import engine,Sim,read_tape,stamp,tape_path,trace


def sha(raw):return hashlib.sha256(raw).hexdigest()


def publish(root,name,payload):
    raw=(json.dumps(payload,sort_keys=True,indent=2)+'\n').encode();p=root/name
    engine.stream_bytes(name,raw);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==raw
    else:
        tmp=p.with_suffix('.part');tmp.write_bytes(raw);tmp.replace(p)
    return sha(raw)


def counts(directory,mode,cases):
    rows=[]
    for c in cases:
        p=tape_path(directory,f'{mode}_11_live',c['id']);r=json.loads(p.read_text());assert r['id']==c['id'] and not r.get('no_completed_interval')
        rows.append(dict(id=r['id'],paid=len(r['durations'])+1,ticks=int(r['steps']),trace_sha256=r['source_sha256']))
    return dict(subjects=rows,per100=sum(100*r['paid']/r['ticks'] for r in rows)/len(rows),
                pooled_per100=100*sum(r['paid']for r in rows)/sum(r['ticks']for r in rows))


def choose(samples,target,base):
    return min(samples,key=lambda r:(abs(r['rate']['per100']-target),abs(r['threshold']-base),r['threshold']))


def crossing(samples,target):
    pairs=[]
    for a in samples:
        for b in samples:
            if a['threshold']<b['threshold'] and (a['rate']['per100']-target)*(b['rate']['per100']-target)<=0:
                pairs.append((a['threshold'],b['threshold']))
    return min(pairs,key=lambda z:(z[1]-z[0],z)) if pairs else None


def search(evaluate,initial,target,tolerance=.3):
    base=initial['threshold'];samples=[initial]
    for k in range(3):
        if abs(choose(samples,target,base)['rate']['per100']-target)<=tolerance or crossing(samples,target):break
        value=base+(1 if initial['rate']['per100']>target else -1)*4*2**k;samples.append(evaluate(value,len(samples)))
    for k in range(6):
        best=choose(samples,target,base);bracket=crossing(samples,target)
        if abs(best['rate']['per100']-target)<=tolerance or not bracket:break
        value=.5*(bracket[0]+bracket[1]);assert all(abs(r['threshold']-value)>1e-7 for r in samples)
        samples.append(evaluate(value,len(samples)))
    best=choose(samples,target,base);ordered=sorted(samples,key=lambda x:x['threshold'])
    return dict(initial=base,samples=samples,selected_threshold=best['threshold'],selected_per100=best['rate']['per100'],
                desired_per100=target,absolute_error=abs(best['rate']['per100']-target),bracket=crossing(samples,target),
                in_tolerance=abs(best['rate']['per100']-target)<=tolerance,
                nonmonotone_steps=sum(b['rate']['per100']>a['rate']['per100']+1e-9 for a,b in zip(ordered,ordered[1:])))


class Native:
    def __init__(self,a):
        self.root=a.root;self.width=a.width;self.until=a.until
        self.pool=ThreadPoolExecutor(a.width)
        self.envs=list(self.pool.map(lambda i:Sim(port=a.port+i,server=str(a.root/'inputs/native_server.py'),log=str(a.root/'logs'/f'native_rate_{i}.log')),range(a.width)))
        self.lang=Language(a.root/'inputs');self.cache={};self.known=set(json.loads((a.root/f'resume_{a.name}.json').read_text()))
        self.registry=engine.sha(a.root/'protocol.json');self.protocol=engine.sha(a.root/'online_rate_protocol.json')
        self.family=json.loads((a.root/'models/family_11_9600.json').read_text());self.code=engine.sha(Path(__file__))

    def close(self):
        list(self.pool.map(lambda e:e.close(),self.envs));self.pool.shutdown()

    def panel(self,group,mode,clock,threshold,cases):
        tag=f'{mode}_11_{clock}';root=self.root;weight=root/'models'/f'{mode}_11_9600.pt'
        if mode not in self.cache:
            assert engine.sha(weight)==self.family['models'][mode];self.cache[mode]=PixelPolicy.load(weight,'cuda').model
        actor=self.cache[mode];actor.threshold.fill_(threshold);threshold=float(actor.threshold)
        lock=dict(tag=tag,study=group,registry=self.registry,protocol=self.protocol,runner=self.code,mode=mode,seed=11,steps=9600,
                  model_sha256=self.family['models'][mode],hazard_threshold=threshold,original_threshold=self.family['thresholds'][mode],
                  family=engine.sha(root/'models/family_11_9600.json'),clock=clock,device=torch.cuda.get_device_name(),
                  implementation={f:engine.sha(root/'code'/f) for f in ['runner.py','pixel_bridge.py','pixel_actor.py']})
        raw=(json.dumps(lock,sort_keys=True)+'\n').encode();engine.stream_bytes(f'{group}/locks/{tag}.json',raw);digest=sha(raw)
        jobs=[c for c in cases if f'{group}/{stamp(tag,c)}' not in self.known];sessions={};frames={};assigned={}
        while sessions or jobs:
            if time.time()>=self.until and not sessions:raise TimeoutError('native rate dispatch deadline')
            new=[]
            for i in range(self.width):
                if i not in sessions and jobs and time.time()<self.until:new.append((i,jobs.pop(0)))
            def reset(it):
                i,c=it;return self.envs[i].fresh_reset(c['suite'],c['task'],c['init'])
            for (i,c),obs in zip(new,self.pool.map(reset,new)):
                donor=read_tape(root/group,tag,c,clock);policy=FreePolicy(actor,clock,donor)
                gen=trace(self.envs[i],self.lang,policy,c,tag,obs,digest,donor,group)
                frames[i]=next(gen);sessions[i]=gen;assigned[i]=c
            active=sorted(sessions);actions=[sessions[i].send(frames[i]) for i in active]
            for i,obs in zip(active,self.pool.map(lambda p:self.envs[p[0]].step(p[1]),zip(active,actions))):
                try:frames[i]=sessions[i].send(obs)
                except StopIteration as result:
                    row=result.value;c=assigned.pop(i);out=io.BytesIO();np.savez_compressed(out,**row);buffer=out.getvalue()
                    path=stamp(tag,c);engine.stream_bytes(f'{group}/{path}',buffer)
                    if clock=='live':
                        ds=np.diff(np.asarray(row['launch'])).tolist();rc=dict(id=c['id'],source=path,source_sha256=sha(buffer),steps=row['steps'],durations=ds or [10],no_completed_interval=not bool(ds))
                        tp=tape_path(root/group,tag,c['id']);publish(root,str(tp.relative_to(root)),rc)
                    print(group,tag,c['id'],row['steps'],len(row['launch']),file=sys.stderr,flush=True);del sessions[i],frames[i]


def main(a):
    root=a.root;spec=json.loads((root/'protocol.json').read_text());source=json.loads((root/'coverage.json').read_text())['qualification_cases'];original=root/'qualification/9600'
    if not capacity(2_100_000_000+750_000_000*a.width,a.until,1_800_000_000):return
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');native=Native(a)
    try:
        initial={m:counts(original,m,source) for m in ('fixed','turn','direct')};target=initial['fixed']['per100'];results={}
        for mode in ('turn','direct'):
            old=float(native.family['thresholds'][mode]);first=dict(threshold=old,group='qualification/9600',rate=initial[mode])
            def evaluate(value,k):
                group=f'native_rate/search/{mode}_r{k:02d}';t=float(np.float32(value));native.panel(group,mode,'live',t,source)
                return dict(threshold=t,group=group,rate=counts(root/group,mode,source))
            results[mode]=search(evaluate,first,target)
        lock=dict(registration=native.protocol,code=native.code,family=engine.sha(root/'models/family_11_9600.json'),practice=initial['fixed'],actors=results)
        publish(root,'native_rate/threshold_lock.json',lock)
        validation=[]
        for c in source:
            q=dict(c);q['id']=q['id'].replace('_i07_','_i26_');q['init']=26;validation.append(q)
        group='native_rate/source_check/9600';native.panel(group,'fixed','live',native.family['thresholds']['fixed'],validation)
        for m in ('turn','direct'):native.panel(group,m,'live',results[m]['selected_threshold'],validation)
        publish(root,'native_rate/source_check.json',{m:counts(root/group,m,validation)for m in ('fixed','turn','direct')})
        # Separate source-only basis on the selected source states for the presentation. The physical tapes already exist.
        cases=spec['final']['cases'];balanced=[c for c in cases if c['task']in(0,4)];others=[c for c in cases if c['task']not in(0,4)]
        for roster in (balanced,others):
            for m,clock in (('turn','live'),('direct','live'),('turn','donor')):
                native.panel('native_rate/final/9600',m,clock,results[m]['selected_threshold'],roster)
    finally:native.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--study');p.add_argument('--name');
    for k in ('width','port','until'):p.add_argument('--'+k,type=int,required=True)
    main(p.parse_args())
