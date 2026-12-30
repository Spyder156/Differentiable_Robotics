"""Execute the intact and literal angle ablations with their own unchanged inference code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from runner import Sim, engine, read_tape, stamp, tape_path, trace
from availability import capacity
from pixel_bridge import Language
import pixel_actor

# The released two standalone actor modules import their parent simply as ``model``.
# Keep the older simulator's equally named actor module unchanged outside these imports.
prior_module=sys.modules.get('model')
sys.modules['model']=pixel_actor
try:
    from intact import IntactPolicy
    from curvature import CurvaturePolicy
finally:
    if prior_module is None:sys.modules.pop('model',None)
    else:sys.modules['model']=prior_module


class RecordedPolicy:
    """Observe canonical model outputs without altering a single input or motor command."""
    def __init__(self, policy_type, model, clock, donor, shadow=False):
        self.inner=policy_type(model,'cuda');self.model=model;self.clock=clock
        self.reference=policy_type(model,'cuda') if shadow else None
        self.pattern=donor['durations'] if donor else [10]
        self.count=0;self.next=0;self.checked=0

    @torch.inference_mode()
    def step(self,front,wrist,q,prev,language,tick):
        force=None if self.clock=='live' else tick==self.next
        result={}
        def camera(module,args,out):
            assert out.shape==(1,2,17,32);result['visual']=out[0].float()
        def path(module,args,out):result['surface']=(args[0][...,:out.shape[-1]]+out)[0,0].float()
        def direction(module,args,out):result['direction']=F.normalize(out[0,0].float(),dim=-1)
        hooks=[self.model.camera.register_forward_hook(camera),self.model.path.register_forward_hook(path),self.model.direction.register_forward_hook(direction)]
        try:action,info=self.inner.step(front,wrist,q,prev,language,tick,force_start=force)
        finally:
            for hook in hooks:hook.remove()
        f,w=result['visual'].half().cpu().numpy();info['front_tokens']=f;info['wrist_tokens']=w
        if info['utility'] is not None:
            surface=result['surface'];v0=surface[1]-surface[0];v1=surface[2]-surface[1]
            turn=F.normalize(v1,dim=-1,eps=1e-5)-F.normalize(v0,dim=-1,eps=1e-5)
            if hasattr(self.model,'kind'):
                assert 'direction' not in result
                axis=torch.zeros_like(v0);score=6*(turn.norm()*((v0.norm()>1e-5)&(v1.norm()>1e-5)).float()-1)
            else:
                axis=result['direction'];signal=turn if self.model.mode=='turn' else F.normalize(surface[2],dim=-1,eps=1e-5)
                score=math.sqrt(len(axis))*(axis*signal).sum()+self.model.offset+.20*(info['pre_age']-10)
            assert abs(float(score)-info['utility'])<2e-5
            info['geometry']=(surface.half().cpu().numpy(),axis.half().cpu().numpy(),float(score))
        if force is not None:
            assert force==info['start']
            if force:
                self.next=tick+self.pattern[self.count%len(self.pattern)];self.count+=1
        if self.reference is not None:
            expected,ref=self.reference.step(front,wrist,q,prev,language,tick,force_start=force)
            assert np.array_equal(action,expected) and np.array_equal(info['state'],ref['state']) and np.array_equal(info['proposal'],ref['proposal'])
            for k in ('age','pre_age','utility','start','threshold'):assert info[k]==ref[k]
            self.checked+=1
        return action,info


def plans(arm,spec,cover):
    clean=spec['final']['cases'];primary=[c for c in clean if c['task'] in (0,4)]
    if arm=='intact':modes=['fixed','direct','turn'];steps=2400
    else:modes=['magnitude','magnitude_stop'];steps=9600
    def wave(phase,cases,clocks):
        for mode in modes:
            jobs=[]
            for clock in clocks:
                if mode=='fixed' and clock!='live':continue
                for case in cases:jobs.append((f'{arm}/{phase}/{steps}',f'{mode}_11_{clock}',clock,case))
            yield mode,jobs
    yield from wave('qualification',cover['qualification_cases'],['live'])
    yield from wave('final',primary,['live','donor','at10'])
    if arm=='intact':
        yield from wave('stress',spec['stress']['cases'],['live','donor'])
        yield from wave('final',[c for c in clean if c['task'] not in (0,4)],['live','donor'])


def save(root,group,tag,clock,case,row):
    out=io.BytesIO();np.savez_compressed(out,**row);raw=out.getvalue();name=stamp(tag,case)
    engine.stream_bytes(f'{group}/{name}',raw)
    if clock=='live':
        ds=np.diff(np.asarray(row['launch'])).tolist();assert all(3<=d<=20 for d in ds)
        source=dict(id=case['id'],source=name,source_sha256=hashlib.sha256(raw).hexdigest(),steps=row['steps'],durations=ds or [10],no_completed_interval=not bool(ds))
        path=tape_path(root/group,tag,case['id']);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(source));tmp.replace(path)
        engine.stream_bytes(f'{group}/{path.relative_to(root/group)}',path.read_bytes())
    print(group,tag,case['id'],row['steps'],len(row['launch']),file=sys.stderr,flush=True)


def run(args):
    root=args.root;arm=args.study;seed=11;steps=2400 if arm=='intact' else 9600
    folder=root/'models'/arm;family=folder/f'family_{seed}_{steps}.json'
    while not family.exists() and time.time()<args.until:time.sleep(5)
    if not family.exists():return
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    factory=IntactPolicy if arm=='intact' else CurvaturePolicy
    fr=json.loads(family.read_text());model_hashes=fr['models'] if arm=='intact' else fr
    spec=json.loads((root/'protocol.json').read_text());cover=json.loads((root/'coverage.json').read_text())
    known=set(json.loads((root/f'resume_{args.name}.json').read_text()));sensor=Language(root/'inputs');locks={}
    # Each independent EGL environment has a measured ~0.7GB working set; the intact
    # model additionally needs source tensors while its CPU checkpoint is decoded.
    if not capacity(2_600_000_000+800_000_000*args.width+(750_000_000 if arm=='intact' else 0),args.until,3_200_000_000):return
    pool=ThreadPoolExecutor(args.width)
    envs=list(pool.map(lambda i:Sim(port=args.port+i,server=str(root/'inputs/native_server.py'),log=str(root/'logs'/f'{arm}_{i}.log')),range(args.width)))
    registry=engine.sha(root/'protocol.json');secondary=engine.sha(root/'supplement_protocol.json')
    signals={key:engine.sha(root/'code'/key) for key in ['supplement.py','pixel_actor.py','intact.py','curvature.py','runner.py']}
    try:
        for mode,jobs in plans(arm,spec,cover):
            jobs=[j for j in jobs if f'{j[0]}/{stamp(j[1],j[3])}' not in known]
            if time.time()>=args.until:return
            if not jobs:continue
            weight=folder/f'{mode}_{seed}_{steps}.pt';receipt=weight.with_suffix('.json');meta=json.loads(receipt.read_text())
            assert engine.sha(weight)==meta['weights']==model_hashes[mode]
            model=factory.load(weight,'cuda').model
            assert abs(float(model.threshold)-meta['calibration']['threshold'])<1e-6
            sessions={};assigned={};frames={}
            while jobs or sessions:
                idle=[i for i in range(args.width) if i not in sessions]
                ready=[]
                for j,(group,tag,clock,case) in enumerate(jobs):
                    if time.time()>=args.until or len(ready)==len(idle):break
                    if clock=='donor' and not tape_path(root/group,f'{mode}_{seed}_live',case['donor']).is_file():continue
                    ready.append(j)
                allocations=list(zip(idle,[jobs[j]for j in ready]))
                for j in reversed(ready):jobs.pop(j)
                def reset(item):
                    i,(_,_,_,c)=item;return envs[i].fresh_reset(c['suite'],c['task'],c['init'])
                for (i,job),obs in zip(allocations,pool.map(reset,allocations)):
                    group,tag,clock,case=job
                    if (group,tag) not in locks:
                        lock=dict(tag=tag,study=group,model_sha256=model_hashes[mode],mode=mode,seed=seed,steps=steps,registry=registry,
                                  secondary=secondary,family=engine.sha(family),model_receipt=engine.sha(receipt),signal=signals,clock=clock,
                                  hazard_threshold=float(model.threshold),device=torch.cuda.get_device_name())
                        raw=(json.dumps(lock,sort_keys=True)+'\n').encode();engine.stream_bytes(f'{group}/locks/{tag}.json',raw)
                        locks[group,tag]=hashlib.sha256(raw).hexdigest()
                    donor=read_tape(root/group,tag,case,clock)
                    policy=RecordedPolicy(factory,model,clock,donor,'qualification' in group and case['suite']=='spatial' and case['task']==0)
                    gen=trace(envs[i],sensor,policy,case,tag,obs,locks[group,tag],donor,group)
                    sessions[i]=gen;frames[i]=next(gen);assigned[i]=job
                ids=sorted(sessions)
                if not ids:
                    if time.time()>=args.until:return
                    raise RuntimeError(('unavailable source tape',jobs[:1]))
                actions=[sessions[i].send(frames[i])for i in ids]
                for i,obs in zip(ids,pool.map(lambda x:envs[x[0]].step(x[1]),zip(ids,actions))):
                    try:frames[i]=sessions[i].send(obs)
                    except StopIteration as result:
                        save(root,*assigned.pop(i),result.value);del sessions[i],frames[i]
            del model,policy,gen;gc.collect();torch.cuda.empty_cache()
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--name',required=True)
    p.add_argument('--study',choices=['intact','literal'],required=True)
    for k in ('width','port','until'):p.add_argument('--'+k,type=int,required=True)
    run(p.parse_args())
