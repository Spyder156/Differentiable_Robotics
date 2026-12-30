"""Causal native study. Tape inputs contain query ticks only, never donor actions or photos."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import rollouts_next as engine
from model import ActorPolicy
from native_dual import Sensor, calibration
from sim_client import Sim


def tape_path(root,tag,case):
    return root/"tapes"/tag/(case+".json")


def stamp(tag, case):
    return f"trials/{tag}/{case['id']}.npz"


def make_jobs(study, spec):
    if study=="pilot":
        cfg=spec["pilot"]
        for mode in cfg["models"]:
            for case in cfg["cases"]:yield f"{mode}_11_live",mode+"_11","live",case
        for schedule in ("donor","at6","at10"):
            for mode in cfg["models"] if schedule=="donor" else cfg["models"][:1]:
                for case in cfg["cases"]:yield f"{mode}_11_{schedule}",mode+"_11",schedule,case
    else:
        cfg=spec["stress"] if study=="stress" else spec["final"]
        for seed in cfg["seeds"]:
            for schedule in ("live","donor","at10","rotated"):
                for mode in cfg["models"]:
                    if schedule not in cfg["schedules"][mode]:continue
                    for case in cfg["cases"]:yield f"{mode}_{seed}_{schedule}",f"{mode}_{seed}",schedule,case


class LegacyPolicy:
    def __init__(self, actor, clock, donor):
        self.inner=ActorPolicy(actor,"cuda");self.clock=clock;self.donor=donor

    def step(self,front,wrist,q,prev,lang,tick):
        split={"at6":6,"at10":10}.get(self.clock)
        if self.donor:
            pattern=self.donor["durations"];split=pattern[(tick//20)%len(pattern)]
        return self.inner.step(front,wrist,q,prev,lang,tick,force_second=split)


def crc(a):
    return engine.array_hash(a)


def trace(env,sensor,policy,case,tag,obs,lock,receipt,study):
    lang=sensor.language[sensor.ids[sensor.clean(obs["task"])]].detach().cpu().numpy()
    start=[env.fingerprint(),crc(obs["img"]),crc(obs["wrist"]),crc(obs["state"])]
    prev=np.zeros(7,np.float32)
    fields="a q prev img wrist_img launch scores age proposal rgb wrist_rgb frames state"
    store={key:[] for key in fields.split()}
    observed_features=defaultdict(list)
    if case["dy"]:
        env._send({"cmd":"set_shift","dy":case["dy"]});assert env._recv()
    for tick in range(int(obs["max_steps"])):
        front,wrist=yield obs["img"],obs["wrist"]
        q=obs["state"]
        action,info=policy.step(front,wrist,q,prev,lang,tick)
        action=np.asarray(action,np.float32);plan=np.asarray(info["proposal"],np.float32)
        for field in ("front_tokens","wrist_tokens"):
            if field in info:observed_features[field].append(info[field])
        if "geometry" in info:
            surface,axis,replay=info["geometry"]
            for field,value in (("candidate_tick",tick),("candidate_surface",surface),("candidate_axis",axis),
                                ("candidate_replay",replay),("candidate_threshold",info["threshold"])):
                observed_features[field].append(value)
        if info["start"]:
            store["launch"].append(tick);store["proposal"].append(plan.copy())
        age=tick-store["launch"][-1]
        assert np.array_equal(action,store["proposal"][-1][age]) and abs(action[6])==1
        for k,v in (("a",action.copy()),("q",q.copy()),("prev",prev),("age",age),
                    ("img",crc(obs["img"])),("wrist_img",crc(obs["wrist"])),
                    ("state",np.asarray(info["state"],np.float16)),
                    ("scores",float("nan") if info["utility"] is None else float(info["utility"]))):
            store[k].append(v)
        if tick%6==0:
            store["frames"].append(tick)
            store["rgb"].append(obs["img"][::4,::4].copy());store["wrist_rgb"].append(obs["wrist"][::4,::4].copy())
        obs.update((yield action));prev=action.copy()
        if obs["done"]:break
    n=tick+1
    store["frames"].append(n);store["rgb"].append(obs["img"][::4,::4].copy());store["wrist_rgb"].append(obs["wrist"][::4,::4].copy())
    end=[env.fingerprint(),crc(obs["img"]),crc(obs["wrist"]),crc(obs["state"])]
    env._send({"cmd":"end_metrics"});g=env._recv()
    assert all(len(v)==n+1 for v in g["fields"].values())
    assert bool(obs["success"])==bool(np.asarray(g["fields"]["clauses"])[-1].all())
    shift=None
    if case["dy"]:env._send({"cmd":"shift_receipt"});shift=env._recv()
    return dict(**store,**observed_features,**case,**g["fields"],shadow_ticks=getattr(policy,"checked",0),tag=tag,task_name=obs["task"],success=bool(obs["success"]),steps=n,
        start=start,end=end,lock=lock,donor_link=json.dumps(receipt,sort_keys=True),study=study,shift=json.dumps(shift,sort_keys=True),
        terminals=np.asarray(g["terminals"],int),objects=np.asarray(g["objects"],str),goals=json.dumps(g["goals"]))


def read_tape(root,tag,case,clock):
    if clock not in ("donor","rotated"):return None
    origin=case["donor"] if clock=="donor" else case["id"]
    src=tape_path(root,tag.rsplit("_",1)[0]+"_live",origin)
    doc=json.loads(src.read_text())
    assert doc["id"]==origin and doc["source"].startswith("trials/")
    return doc


def main(a):
    root=a.root;torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    spec=json.loads((root/"protocol.json").read_text());registry=engine.sha(root/"protocol.json")
    if a.study!="pilot":
        from pixel_bridge import pixel_assets
    else:
        sensor=Sensor(root,"ordered");calibration(root,"ordered",sensor)
    cache={};provenance={}
    known=json.loads((root/f"resume_{a.name}.json").read_text())
    pool=ThreadPoolExecutor(a.width)
    server=root/"inputs"/("stress_server.py" if a.study=="stress" else "server.py")
    envs=list(pool.map(lambda i:Sim(port=a.port+i,server=str(server),log=str(root/"logs"/f"{a.name}_{a.port+i}.log")),range(a.width)))
    pending=deque(j for j in make_jobs(a.study,spec) if stamp(j[0],j[3]) not in known)
    active={};frames={};job_info={}
    try:
        while active or pending:
            ready=[]
            if time.time()<a.until:
                seen=len(pending)
                for attempt in range(seen):
                    if len(ready)+len(active)==a.width:break
                    job=pending.popleft();tag,model,clock,case=job
                    model_path=root/"models"/(model+".pt")
                    if not model_path.exists():
                        pending.append(job);continue
                    if clock in ("donor","rotated"):
                        other=case["donor"] if clock=="donor" else case["id"]
                        if not tape_path(root,tag.rsplit("_",1)[0]+"_live",other).exists():
                            pending.append(job);continue
                    ready.append(job)
            if not active and not ready:
                if time.time()>=a.until or not pending:break
                time.sleep(2);continue
            free=[i for i in range(a.width) if i not in active]
            def reset(item):
                i,(_,_,_,c)=item
                return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
            items=list(zip(free,ready))
            for (i,(tag,model,clock,case)),obs in zip(items,pool.map(reset,items)):
                model_path=root/"models"/(model+".pt")
                if model not in cache:
                    if a.study=="pilot":
                        cache[model]=ActorPolicy.load(model_path,"cuda").model
                    else:
                        cache[model],sensor=pixel_assets(root,model_path)
                if tag not in provenance:
                    entry=dict(tag=tag,study=a.study,model_sha256=engine.sha(model_path),registry=registry,runner=engine.sha(Path(__file__)),
                               actuator=engine.sha(root/"legacy/code/model.py") if a.study=="pilot" else engine.sha(root/"code/pixel_bridge.py"))
                    raw=(json.dumps(entry,sort_keys=True)+"\n").encode()
                    engine.stream_bytes("locks/"+tag+".json",raw)
                    provenance[tag]=hashlib.sha256(raw).hexdigest()
                donor=read_tape(root,tag,case,clock)
                if a.study=="pilot":
                    policy=LegacyPolicy(cache[model],clock,donor)
                else:
                    from pixel_bridge import FreePolicy
                    policy=FreePolicy(cache[model],clock,donor)
                gen=trace(envs[i],sensor,policy,case,tag,obs,provenance[tag],donor,a.study)
                active[i]=gen;frames[i]=next(gen);job_info[i]=(tag,model,clock,case)
            working=sorted(active)
            if not working:continue
            f,w=sensor.encode_pair([frames[i][0] for i in working],[frames[i][1] for i in working]) if a.study=="pilot" else (
                [frames[i][0] for i in working],[frames[i][1] for i in working])
            actions=[active[i].send((front,wrist))for i,front,wrist in zip(working,f,w)]
            for i,obs in zip(working,pool.map(lambda p:envs[p[0]].step(p[1]),zip(working,actions))):
                try:frames[i]=active[i].send(obs)
                except StopIteration as result:
                    row=result.value;tag,model,clock,case=job_info.pop(i)
                    out=io.BytesIO();np.savez_compressed(out,**row);raw=out.getvalue()
                    name=stamp(tag,case);engine.stream_bytes(name,raw)
                    if clock=="live":
                        ticks=np.asarray(row["launch"]);ticks=ticks[ticks%20!=0] if a.study=="pilot" else ticks
                        durations=(ticks%20).tolist() if a.study=="pilot" else np.diff(ticks).tolist()
                        assert durations
                        src=dict(id=case["id"],source=name,source_sha256=hashlib.sha256(raw).hexdigest(),durations=durations,steps=row["steps"])
                        path=tape_path(root,tag,case["id"]);path.parent.mkdir(exist_ok=True,parents=True)
                        tmp=path.with_suffix(".part");tmp.write_text(json.dumps(src));tmp.replace(path)
                        engine.stream_bytes(str(path.relative_to(root)),path.read_bytes())
                    print(tag,case["id"],row["steps"],int(row["success"]),file=sys.stderr,flush=True)
                    del active[i],frames[i]
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    for k in ("study","name"):p.add_argument("--"+k,required=True)
    for k in ("port","width","until"):p.add_argument("--"+k,type=int,required=True)
    main(p.parse_args())
