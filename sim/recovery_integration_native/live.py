"""Execute a learned ACT and a causal gate jointly in native LIBERO, with no hidden-state input."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from driver import ROOT,Engine,HORIZON,Camera,Controller,emit,fields,h,photo,read_actor
import os
import sys
from stream import save,finish

def model_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def exact_clock_call(fn,*args):
    """Match head fitting while preserving the deployed ACT's own attention kernel."""
    initial=torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        return fn(*args)
    finally:
        torch.backends.mha.set_fastpath_enabled(initial)

def live_episode(row,actor,reference_actor,cam,policy,model_tag,weight_sha,gatefile):
    obs=yield ("reset",dict(cmd="reset",row=row))
    instruction=obs["instruction"];idx=cam.ids[cam.clean(instruction)]
    lang=cam.language[idx];ctrl=Controller(actor,lang);clock=None
    if policy in ("signed","direct"):
        from stream_clock import LiveClock
        clock=exact_clock_call(lambda:LiveClock.from_file(gatefile,reference_actor,lang,family="act_query",name=policy))
    first=obs["initial"];names=obs["names"];target=obs["target"];phase=row["phases"]
    deadline=max(15,5+10*int(np.floor((phase["close"]-11)/10+.5)))
    lag=max(10,10*int(np.floor((phase["decision"]-(phase["close"]-6))/10+.5)))
    early=late=None;fire=-1;last_launch=-1;plan=None;prev=np.zeros(7,np.float32);trigger="unreached"
    trace=fields("z q prev a ticks launch proposal frames rgb wrist physics q_hash front_hash wrist_hash truth_grasp truth_rise truth_touch truth_clauses")
    opportunities=[]
    for t in range(HORIZON[row["meta"]["suite"]]+1):
        im,w,q=obs["img"],obs["wrist"],obs["q"]
        for k,v in (("physics",obs["physics"]),("q_hash",h(q)),("front_hash",h(im)),("wrist_hash",h(w)),
                    ("truth_grasp",obs["grasp"]),("truth_rise",obs["rise"]),("truth_touch",obs["touch"]),("truth_clauses",obs["clauses"])):
            trace[k].append(v)
        terminal=bool(obs["done"])or t==HORIZON[row["meta"]["suite"]]
        if t%8==0 or terminal:
            trace["frames"].append(t);trace["rgb"].append(photo(im));trace["wrist"].append(photo(w))
        if terminal:break
        z=yield ("encode",im)
        ctrl.hist.append((z.copy(),q.copy(),prev.copy(),t))
        if clock is not None and fire<0:clock.observe(z,q,prev,t,plan,last_launch if plan is not None else None)
        stage=None
        if t>=15 and t%10==5 and early is None:
            close=prev[6]<0 and bool((plan[t-last_launch:10,6]>0).any())
            if close or t>=deadline:
                early=t;late=early+lag;trigger="queued_close" if close else "reference_deadline"
        if fire<0:
            if t==early:stage="early"
            elif t==late:stage="late"
        request=False
        if stage:
            utility=0.;per_seed=[]
            if clock is not None:
                result=exact_clock_call(clock.score)
                if isinstance(result,dict):utility,per_seed,request=result["utility"],result["per_seed"],result["request"]
                else:utility,per_seed,request=result
                utility=float(utility);per_seed=np.asarray(per_seed,dtype=float).tolist();request=bool(request)
            else:request=policy=="always_"+stage
            opportunities.append(dict(tick=t,stage=stage,score=utility,per_seed=per_seed,request=request,
                                      cursor=t-last_launch,queued_sha=h(plan)))
            if request:fire=t
        if t%10==0 or request:
            plan=emit(actor,ctrl);last_launch=t;trace["launch"].append(t);trace["proposal"].append(plan.copy())
        cmd=plan[t-last_launch].copy()
        for k,v in (("ticks",t),("z",z),("q",q),("prev",prev),("a",cmd)):trace[k].append(v)
        obs=yield ("step",dict(cmd="step",a=cmd.tolist()));prev=obs["applied"]
        assert np.array_equal(prev,cmd)
    data={k:np.asarray(v)for k,v in trace.items()}
    data.update(id=row["id"],model=model_tag,policy=policy,initial=first,task_name=row["task_name"],task_index=idx,
        instruction=instruction,success=bool(obs["done"]),steps=t,early=-1 if early is None else early,
        late=late if late is not None and late<t else -1,fork=fire,trigger=trigger,truth_target=target,truth_objects=names,
        opportunities=json.dumps(opportunities),actor_sha256=weight_sha,gate_sha256=model_sha(gatefile)if clock is not None else "")
    folder="test/live" if row["split"]=="test" else "source/parity"
    save(f'{folder}/{model_tag}_{policy}/{row["id"]}.npz',data)

def vector(rows,width,factory):
    it=iter(rows);eng=[Engine(i)for i in range(min(width,len(rows)))];workers={}
    try:
        for e in eng:e.connect()
        def take(i):
            row=next(it,None)
            if row is None:workers.pop(i,None);return
            case=factory(row);workers[i]=[case,next(case)]
        for i in range(len(eng)):take(i)
        while workers:
            native=[i for i,(_,msg)in workers.items() if msg[0]!="encode"]
            enc=[i for i,(_,msg)in workers.items() if msg[0]=="encode"]
            for i in native:eng[i].conn.send(workers[i][1][1])
            results={}
            for n in range(0,len(enc),8):
                batch=enc[n:n+8];results.update(zip(batch,vector.camera.encode([workers[i][1][1]for i in batch])))
            for i in native:results[i]=eng[i].conn.recv()
            for i,value in results.items():
                try:workers[i][1]=workers[i][0].send(value)
                except StopIteration:take(i)
    finally:
        for e in eng:e.close()

def main(a):
    p=json.loads((ROOT/"protocol.json").read_text());control=json.loads((ROOT/"controls_protocol.json").read_text())
    assert model_sha(ROOT/"protocol.json")==control["protocol"]
    cal=Path(os.environ["INERTIA_V1C"]);cam=Camera(ROOT/"inputs",cal);vector.camera=cam
    actor=read_actor(a.weights);sha=model_sha(a.weights);prior=read_actor(ROOT/"bidi_11.pt") if any(x in ("signed","direct")for x in a.policies)else None
    rows=[r for r in p["rows"] if r["id"]in control["planned_native"]]
    if a.source_parity:
        rows=[r for r in p["rows"] if r["split"]=="source" and r["init"]==p["layouts"]["source"][0] and ((r["task_name"]=="object_6" and r["mode"]=="nominal")or(r["task_name"]=="10_2" and r["mode"]=="slip"))]
    if a.count:rows=rows[:a.count]
    for policy in a.policies:
        done=set()
        if a.resume:
            done={s.strip() for s in a.resume.read_text().splitlines()}
        remaining=[r for r in rows if f'test/live/{a.tag}_{policy}/{r["id"]}.npz' not in done]
        if remaining:vector(remaining,a.width,lambda r:live_episode(r,actor,prior,cam,policy,a.tag,sha,a.gates))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--weights",type=Path,required=True);p.add_argument("--tag",required=True)
    p.add_argument("--policies",nargs="+",choices=["fixed","signed","direct","always_early","always_late"],required=True)
    p.add_argument("--source-parity",action="store_true");p.add_argument("--gates",type=Path);p.add_argument("--width",type=int,default=7);p.add_argument("--count",type=int);p.add_argument("--resume",type=Path)
    try:main(p.parse_args())
    finally:finish()
