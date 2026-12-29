"""Run the persistent learned intention from native observed histories and grade real task endpoints."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from driver import ROOT,HORIZON,Camera,Controller,fields,h,photo,read_actor
from live import model_sha,vector,exact_clock_call
from intention import load
from stream import save,finish

def causal_features(base,lang,trace,early,late,observed_ticks=None):
    from stream_clock import emitted,held_suffix
    d={k:np.asarray(trace[k])for k in ("z","q","prev","ticks","launch","proposal")}
    out={k:[]for k in ("emission","queue","age","available","times")}
    for t in ((early,late) if observed_ticks is None else observed_ticks):
        exists=t is not None and 0<=t<len(d["z"]);out["available"].append(exists);out["times"].append(t if exists else -1)
        if not exists:
            out["emission"].append(np.zeros((9,192),"f"));out["queue"].append(np.zeros((9,20,9),"f"));out["age"].append(np.zeros(9,"f"));continue
        observations=np.maximum(0,np.arange(t-8,t+1));ix=np.maximum(0,observations[:,None]+np.arange(-11,1))
        e=exact_clock_call(emitted,base,d["z"][ix],d["q"][ix],d["prev"][ix],d["ticks"][ix],lang)
        queue=[];ages=[]
        for k in observations:
            j=np.searchsorted(d["launch"],k,side="left")-1
            live,age=held_suffix(d["proposal"][j]if j>=0 else None,int(d["launch"][j])if j>=0 else None,k)
            queue.append(live);ages.append(age)
        out["emission"].append(e.numpy());out["queue"].append(queue);out["age"].append(ages)
    return {**{k:np.asarray(v)for k,v in out.items()},"language":lang.detach().cpu().numpy()}

def run_one(row,mode,base,adapter,camera,common,weight,gate=None,gate_sha="",prefix_root="intent",grid=None,forced_tick=None,release_offsets=None,forced_release=None,exit_gate=None):
    obs=yield ("reset",dict(cmd="reset",row=row))
    langtext=obs["instruction"];idx=camera.ids[camera.clean(langtext)];language=camera.language[idx]
    ctrl=Controller(base,language);clock=gate.fork(language)if gate is not None else None
    exit_clock=exit_gate.fork(language) if exit_gate is not None else None
    release_events=[];released=-1
    if release_offsets is not None:
        release_offsets=tuple(sorted(set(map(int,release_offsets))))
        assert release_offsets and all(d>0 and d%10==5 for d in release_offsets)
        assert forced_release is None or forced_release in release_offsets
    else:assert forced_release is None and exit_gate is None
    if grid is None:
        c=row["phases"];fallback=max(15,5+10*int(np.floor((c["close"]-11)/10+.5)))
        lag=max(10,10*int(np.floor((c["decision"]-c["close"]+6)/10+.5)))
    else:
        grid=tuple(sorted(set(map(int,grid))))
        assert grid and all(t>=5 and t%10==5 for t in grid)
        assert forced_tick is None or forced_tick in grid
    previous=np.zeros(7,np.float32);plan=None;launched=-1;early=late=None;trigger="unreached"
    first=obs["initial"];objs=obs["names"];target=obs["target"];fire=-1;active=False;q0=onset=None
    metrics=[];prefix_error={k:0 for k in ("q","a","front","wrist","physics")}
    trace=fields("z q prev a ticks launch proposal frames rgb wrist physics q_hash front_hash wrist_hash truth_grasp truth_rise truth_touch truth_clauses option_active")
    for t in range(HORIZON[row["meta"]["suite"]]+1):
        im,w,q=obs["img"],obs["wrist"],obs["q"];front,wr=h(im),h(w)
        for k,v in (("physics",obs["physics"]),("q_hash",h(q)),("front_hash",front),("wrist_hash",wr),
                  ("truth_grasp",obs["grasp"]),("truth_rise",obs["rise"]),("truth_touch",obs["touch"]),("truth_clauses",obs["clauses"])):
            trace[k].append(v)
        end=obs["done"] or t==HORIZON[row["meta"]["suite"]]
        if t%8==0 or end:
            trace["frames"].append(t);trace["rgb"].append(photo(im));trace["wrist"].append(photo(w))
        if common is not None and fire<0 and t<len(common["q"]):
            prefix_error["q"]+=int(not np.array_equal(q,common["q"][t]))
            for k,val in (("front",front),("wrist",wr),("physics",obs["physics"])):
                if k in common:prefix_error[k]+=int(val!=common[k][t])
        if end:break
        z=yield ("encode",im)
        ctrl.hist.append((z.copy(),q.copy(),previous.copy(),t))
        if clock is not None and fire<0:clock.observe(z,q,previous,t,plan,launched if plan is not None else None)
        if exit_clock is not None and released<0:
            exit_clock.observe(z,q,previous,t,plan,launched if plan is not None else None)
        if grid is None and early is None and t>=15 and t%10==5:
            closing=previous[6]<0 and bool((plan[t-launched:10,6]>0).any())
            if closing or t>=fallback:
                early=t;late=t+lag;trigger="queued_close" if closing else "reference_deadline"
        if grid is None:
            stage=("early" if t==early else "late" if t==late else None) if fire<0 else None
        else:
            stage=f"grid_{t}" if fire<0 and t in grid else None
        query=False
        if stage:
            score=exact_clock_call(clock.score)if clock is not None else None
            query=bool(score["request"])if score is not None else (t==forced_tick if grid is not None else mode.startswith(stage+"_"))
            metrics.append(dict(tick=t,stage=stage,trigger=query,utility=score["utility"] if score else None,
                                per_seed=score["per_seed"] if score else [],prior_launch=launched,cursor=t-launched,prior_plan=h(plan)))
            if query:fire=t;active=not mode.endswith("_neutral") and mode!="late_reflex"
        if release_offsets is not None and active and (t-fire) in release_offsets:
            assert t%10==0
            score=exact_clock_call(exit_clock.score) if exit_clock is not None else None
            turn_off=bool(score["request"]) if score is not None else (t-fire)==forced_release
            release_events.append(dict(tick=t,age=t-fire,release=turn_off,queue_age=t-launched,previous_plan_sha=h(plan),
                                       utility=None if score is None else float(score["utility"]),
                                       per_seed=[] if score is None else list(score["per_seed"])))
            if turn_off:active=False;released=t
        if t%10==0 or query:
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                m=base.mix(*ctrl.batch())
                if query:
                    onset=m[:,-1].half().clone()
                    q0=torch.as_tensor(q,device="cuda")[None].clone()
                if active:
                    pred,_=adapter(base,m.half(),onset,torch.as_tensor(q,device="cuda")[None],q0,
                                torch.as_tensor(previous,device="cuda")[None],torch.tensor([t-fire],device="cuda"))
                else:pred,_=adapter(base,m,None,None,None,None,None,active=False)
                plan=base.native(pred.float())[0].cpu().numpy()
            launched=t
            if common is not None and fire<0 and t in common["plans"]:plan=common["plans"][t]
            trace["launch"].append(t);trace["proposal"].append(plan.copy())
        command=plan[t-launched].copy()
        if mode=="late_reflex" and fire>=0 and 0<=t-fire<8:
            command=np.array([0,0,.85,0,0,0,-1],dtype=np.float32)
        if common is not None and fire<0 and t<len(common["a"]):
            prefix_error["a"]+=int(not np.array_equal(command,common["a"][t]));command=common["a"][t]
        for k,v in (("ticks",t),("z",z),("q",q),("prev",previous),("a",command),("option_active",active)):trace[k].append(v)
        obs=yield ("step",dict(cmd="step",a=command.tolist()));previous=obs["applied"];assert np.array_equal(command,previous)
    data={k:np.asarray(v)for k,v in trace.items()};visible_late=late if late is not None and late<len(trace["q"])else None
    data.update(id=row["id"],mode=mode,success=bool(obs["done"]),steps=t,fork=fire,
                early=-1 if early is None else early,late=-1 if visible_late is None else visible_late,
                actor_sha256=weight,gate_sha256=gate_sha,initial=first,initial_match=(first==common["initial"])if common else True,
                prefix_error=json.dumps(prefix_error),opportunities=json.dumps(metrics),trigger=trigger,
                task_name=row["task_name"],instruction=langtext,task_index=idx,truth_target=target,truth_objects=objs)
    if release_offsets is not None:
        data.update(release_tick=released,release_candidates=np.asarray(release_offsets),exit_opportunities=json.dumps(release_events))
    save(f'{prefix_root}/{row["split"]}/{mode}/{row["id"]}.npz',data)
    if mode=="carry":
        features=causal_features(base,language,trace,early,visible_late,observed_ticks=grid)
        save(f'{prefix_root}/{row["split"]}/features/{row["id"]}.npz',dict(id=row["id"],**features))
        return dict(initial=first,a=data["a"],q=data["q"],front=data["front_hash"],wrist=data["wrist_hash"],
                    physics=data["physics"],plans=dict(zip(data["launch"],data["proposal"])))

def main(a):
    spec=json.loads((ROOT/"intent_protocol.json").read_text());original=json.loads((ROOT/"protocol.json").read_text())
    rows=spec["calibration"] if a.phase=="calibration" else [r for r in original["rows"] if r["id"]in spec["target"]]
    cam=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=cam
    base=read_actor(ROOT/"bidi_11.pt");adapter=load(a.adapter)
    gate_sha="";gates={mode:None for mode in a.modes}
    if {"signed","direct"}&set(a.modes):
        from stream_clock import LiveClock
        for mode in set(a.modes)&{"signed","direct"}:
            gates[mode]=exact_clock_call(lambda:LiveClock.from_file(a.gates,base,cam.language[0],family="learned_option",name=mode))
        gate_sha=model_sha(a.gates)
    weight=model_sha(a.adapter);bank=np.load(a.common) if a.common else None
    def case(row):
        common=None;rid=row["id"]
        if bank is not None:
            common={k:bank[f"{rid}__{k}"]for k in ("a","q","initial")}
            common["plans"]=dict(zip(bank[f"{rid}__launch"],bank[f"{rid}__proposal"]))
        for mode in a.modes:
            dataset=yield from run_one(row,mode,base,adapter,cam,common,weight,gates[mode],gate_sha)
            if mode=="carry":common=dataset
    if a.reflex_subset:
        assert a.phase=="test" and a.modes==["late_reflex"]
        included=json.loads((ROOT/"option/reflex_protocol.json").read_text())["ids"]
        rows=[r for r in rows if r["id"]in included]
    if a.neutral_subset:
        tasks=sorted({r["task_name"]for r in rows});layouts=original["layouts"]["test"];modes=["nominal","offset_near","offset_far","slick","slip"]
        rows=[r for r in rows if r["mode"]==modes[(tasks.index(r["task_name"])+2*layouts.index(r["init"]))%5]]
    if a.limit:rows=rows[:a.limit]
    partial=ROOT/"option/calibration_partial.json"
    if a.phase=="calibration" and not a.partial and partial.exists():
        receipt=json.loads(partial.read_text())
        assert receipt["weight"]==weight and receipt["registry"]==model_sha(ROOT/"intent_protocol.json")
        rows=[r for r in rows if r["id"]not in receipt["cases"]]
    vector(rows,a.width,case)
    return [r["id"]for r in rows]

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["calibration","test"]);p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--gates",type=Path);p.add_argument("--common",type=Path);p.add_argument("--modes",nargs="+",required=True)
    p.add_argument("--reflex-subset",action="store_true");p.add_argument("--partial",action="store_true");p.add_argument("--neutral-subset",action="store_true");p.add_argument("--width",type=int,default=7);p.add_argument("--limit",type=int)
    args=p.parse_args()
    try:completed=main(args)
    finally:finish()
    if args.partial:
        assert args.phase=="calibration" and args.modes==["carry","early_active","late_active"]
        tmp=ROOT/"option/calibration_partial.part"
        tmp.write_text(json.dumps(dict(weight=model_sha(args.adapter),registry=model_sha(ROOT/"intent_protocol.json"),cases=completed)))
        tmp.replace(ROOT/"option/calibration_partial.json")
