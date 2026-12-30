"""Apply a timing tape from the same physical start under the opposite unexpected displacement."""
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
from runner import engine,Sim,stamp,tape_path,trace


def other(case):
    prefix,sign=case['id'].rsplit('_',1);assert sign in ('ypos','yneg')
    return prefix+('_yneg' if sign=='ypos' else '_ypos')


def run(a):
    root=a.root;group='stress/9600';tag='turn_11_opposite';mode='turn'
    roster=json.loads((root/'protocol.json').read_text())['stress']['cases']
    known=set(json.loads((root/f'resume_{a.name}.json').read_text()));cases=[c for c in roster if f'{group}/{stamp(tag,c)}' not in known]
    if not cases:return
    while time.time()<a.until and not all(tape_path(root/group,'turn_11_live',other(c)).is_file() for c in cases):time.sleep(7)
    if time.time()>=a.until or not capacity(2_000_000_000+700_000_000*a.width,a.until,1_500_000_000):return
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');weight=root/'models/turn_11_9600.pt'
    family=root/'models/family_11_9600.json';fr=json.loads(family.read_text());assert engine.sha(weight)==fr['models']['turn']
    actor=PixelPolicy.load(weight,'cuda').model;lang=Language(root/'inputs')
    lock=dict(tag=tag,study=group,model_sha256=fr['models']['turn'],mode=mode,seed=11,steps=9600,registry=engine.sha(root/'protocol.json'),
              secondary=engine.sha(root/'opposite_pulse.json'),family=engine.sha(family),clock='opposite',device=torch.cuda.get_device_name(),
              runtime={k:engine.sha(root/'code'/k)for k in ('opposite.py','runner.py','pixel_bridge.py','pixel_actor.py')},hazard_threshold=float(actor.threshold))
    raw=(json.dumps(lock,sort_keys=True)+'\n').encode();engine.stream_bytes(f'{group}/locks/{tag}.json',raw);digest=hashlib.sha256(raw).hexdigest()
    pool=ThreadPoolExecutor(a.width);envs=list(pool.map(lambda i:Sim(port=a.port+i,server=str(root/'inputs/native_server.py'),log=str(root/'logs'/f'opposite_{i}.log')),range(a.width)))
    tasks={};frames={};assigned={}
    try:
        while cases or tasks:
            slots=[i for i in range(a.width)if i not in tasks];new=[]
            for i in slots:
                if not cases or time.time()>=a.until:break
                new.append((i,cases.pop(0)))
            def reset(item):
                i,c=item;return envs[i].fresh_reset(c['suite'],c['task'],c['init'])
            for (i,c),ob in zip(new,pool.map(reset,new)):
                donor=json.loads(tape_path(root/group,'turn_11_live',other(c)).read_text());assert donor['id']==other(c)
                actor_step=FreePolicy(actor,'opposite',donor);gen=trace(envs[i],lang,actor_step,c,tag,ob,digest,donor,group)
                frames[i]=next(gen);tasks[i]=gen;assigned[i]=c
            active=sorted(tasks)
            if not active:break
            actions=[tasks[i].send(frames[i])for i in active]
            for i,ob in zip(active,pool.map(lambda p:envs[p[0]].step(p[1]),zip(active,actions))):
                try:frames[i]=tasks[i].send(ob)
                except StopIteration as result:
                    row=result.value;out=io.BytesIO();np.savez_compressed(out,**row);case=assigned.pop(i)
                    engine.stream_bytes(f'{group}/{stamp(tag,case)}',out.getvalue());del frames[i],tasks[i]
                    print(case['id'],row['steps'],len(row['launch']),file=sys.stderr,flush=True)
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--name');p.add_argument('--study');
    for k in ('width','port','until'):p.add_argument('--'+k,type=int,required=True)
    run(p.parse_args())
