"""Run free-renewal and timing interventions on common native engines."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pixel_bridge import FreePolicy, Language, VerifiedPolicy
from pixel_actor import PixelPolicy
import source_cadence
from runner import engine, read_tape, stamp, tape_path, trace, Sim


def enrollment(spec,coverage):
    jobs=[]
    def enter(group,modes,seeds,steps,cases,clocks):
        for case in cases:
            for seed in seeds:
                for mode in modes:
                    for clock in clocks[mode]:
                        tag=f"{mode}_{seed}_{clock}"
                        jobs.append((group,mode,seed,steps,tag,clock,case))
    modes=spec["final"]["models"];live={m:["live"] for m in modes}
    for steps in (600,2400,9600):
        enter(f"qualification/{steps}",modes,[11,22,33],steps,coverage["qualification_cases"],live)
    for seeds in ([11],[22,33]):
        enter("final/9600",modes,seeds,9600,spec["final"]["cases"],live)
        enter("stress/9600",modes,seeds,9600,spec["stress"]["cases"],spec["stress"]["schedules"])
        enter("final/9600",modes,seeds,9600,spec["final"]["cases"],
              {m:[c for c in spec["final"]["schedules"][m] if c!="live"] for m in modes})
    source_modes=["direct","turn"]
    enter("final/9600",source_modes,[11],9600,spec["final"]["cases"],{m:["source_mean"] for m in source_modes})
    first=[case for case in spec["final"]["cases"] if case["task"] in (0,4)]
    enter("final/9600",source_modes,[11],9600,first,{m:["source_shuffle"] for m in source_modes})
    for steps in (600,2400):
        enter(f"final/{steps}",modes,[11],steps,spec["final"]["cases"],live)
    return jobs


def main(a):
    root=a.root
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    spec=json.loads((root/"protocol.json").read_text())
    cover=json.loads((root/"coverage.json").read_text())
    registry=engine.sha(root/"protocol.json");runtime=engine.sha(Path(__file__))
    read_only=dict(pixel=engine.sha(root/"code/pixel_actor.py"),bridge=engine.sha(root/"code/pixel_bridge.py"),
                   native_trace=engine.sha(root/"code/runner.py"),native_sensor=engine.sha(root/"inputs/sim_server.py"),
                   native_intervention=engine.sha(root/"inputs/native_server.py"),
                   native_measurements=engine.sha(root/"inputs/native_probe.py"),source_cadence=engine.sha(root/"code/source_cadence.py"),
                   calibration=engine.sha(root/"coverage.json"),budget=engine.sha(root/"budget_protocol.json"))
    sensor=Language(root/"inputs")
    resumed=set(json.loads((root/f"resume_{a.name}.json").read_text()))
    jobs=[j for j in enrollment(spec,cover) if f"{j[0]}/{stamp(j[4],j[6])}" not in resumed]
    pool=ThreadPoolExecutor(a.width)
    envs=list(pool.map(lambda i:Sim(port=a.port+i,server=str(root/"inputs/native_server.py"),
                                    log=str(root/"logs"/f"{a.name}_{a.port+i}.log")),range(a.width)))
    sessions={};frames={};assigned={};models={};locks={};families={}
    try:
        while jobs or sessions:
            occupied=set(sessions)
            free=[i for i in range(a.width) if i not in occupied]
            ready=[]
            for j,job in enumerate(jobs):
                if time.time()>=a.until or len(ready)==len(free):break
                group,mode,seed,steps,tag,clock,case=job
                family=root/"models"/f"family_{seed}_{steps}.json"
                if not family.is_file():continue
                if clock in ("source_mean","source_shuffle"):
                    if not all(p.is_file() for p in source_cadence.sources(root,mode,seed,steps,cover["qualification_cases"])):continue
                if clock in ("donor","rotated"):
                    source=case["donor"] if clock=="donor" else case["id"]
                    if not tape_path(root/group,tag.rsplit("_",1)[0]+"_live",source).is_file():continue
                ready.append((j,job))
            for j,_ in reversed(ready):jobs.pop(j)
            allocations=[(i,job)for i,(_,job)in zip(free,ready)]
            def reset(item):
                i,(_,_,_,_,_,_,c)=item
                return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
            for (i,job),obs in zip(allocations,pool.map(reset,allocations)):
                group,mode,seed,steps,tag,clock,case=job;key=(mode,seed,steps)
                family=root/"models"/f"family_{seed}_{steps}.json"
                if (seed,steps) not in families:families[seed,steps]=json.loads(family.read_text())
                fr=families[seed,steps]
                base=f"{mode}_{seed}_{steps}"
                if key not in models:
                    wt=root/"models"/(base+".pt");checked=engine.sha(wt)
                    assert checked==fr["models"][mode],base
                    fit=json.loads((root/"models"/(base+".json")).read_text())
                    assert fit["sha256"]==checked and fit["schedule_sha256"]==fr["training_schedule"]
                    actor=PixelPolicy.load(wt,"cuda").model
                    assert abs(float(actor.threshold)-fr["thresholds"][mode])<.000001
                    models[key]=actor
                if (group,tag) not in locks:
                    rc=dict(tag=tag,study=group,model_sha256=fr["models"][mode],mode=mode,seed=seed,steps=steps,registry=registry,
                            family=engine.sha(family),model_receipt=engine.sha(root/"models"/(base+".json")),runner=runtime,
                            signal=read_only,clock=clock,hazard_threshold=fr["thresholds"][mode],device=torch.cuda.get_device_name())
                    raw=(json.dumps(rc,sort_keys=True)+"\n").encode()
                    engine.stream_bytes(f"{group}/locks/{tag}.json",raw);locks[group,tag]=hashlib.sha256(raw).hexdigest()
                if clock in ("source_mean","source_shuffle"):
                    files=source_cadence.sources(root,mode,seed,steps,cover["qualification_cases"])
                    donor=source_cadence.receipt(files,case,mode,seed,clock)
                else:
                    donor=read_tape(root/group,tag,case,clock)
                policy=FreePolicy(models[key],clock,donor)
                if group.startswith("qualification/") and case["suite"]=="spatial" and case["task"]==0:
                    policy=VerifiedPolicy(policy,models[key])
                gen=trace(envs[i],sensor,policy,case,tag,obs,locks[group,tag],donor,group)
                sessions[i]=gen;frames[i]=next(gen);assigned[i]=job
            if not sessions:
                if time.time()>=a.until or not jobs:break
                time.sleep(2);continue
            ids=sorted(sessions)
            actions=[sessions[i].send(frames[i])for i in ids]
            for i,obs in zip(ids,pool.map(lambda it:envs[it[0]].step(it[1]),zip(ids,actions))):
                try:frames[i]=sessions[i].send(obs)
                except StopIteration as result:
                    row=result.value;group,mode,seed,steps,tag,clock,case=assigned.pop(i)
                    out=io.BytesIO();np.savez_compressed(out,**row);raw=out.getvalue()
                    name=stamp(tag,case);engine.stream_bytes(f"{group}/{name}",raw)
                    if clock=="live":
                        durations=np.diff(np.array(row["launch"],dtype=int)).tolist()
                        assert all(3<=v<=20 for v in durations)
                        # A solved trial shorter than two launches has no observed completed duration.
                        # Only in this explicitly logged edge case use fixed10 as the donor fallback.
                        src=dict(id=case["id"],source=name,source_sha256=hashlib.sha256(raw).hexdigest(),steps=row["steps"],
                                 durations=durations or [10],no_completed_interval=not bool(durations))
                        path=tape_path(root/group,tag,case["id"]);path.parent.mkdir(exist_ok=True,parents=True)
                        tmp=path.with_suffix(".part");tmp.write_text(json.dumps(src));tmp.replace(path)
                        engine.stream_bytes(f"{group}/{path.relative_to(root/group)}",path.read_bytes())
                    print(group,tag,case["id"],len(row["launch"]),row["steps"],file=sys.stderr,flush=True)
                    del sessions[i],frames[i]
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    for k in ("name","study"):p.add_argument("--"+k,required=True)
    for k in ("port","width","until"):p.add_argument("--"+k,type=int,required=True)
    main(p.parse_args())
