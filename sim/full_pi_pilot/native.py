"""Matched from-reset full-size policy execution and an independent positive grading control."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from sim_client import Sim

ROOT=Path(os.environ.get("FULL_PI_ROOT","/workspace/full_pi_pilot"))
MAX={"spatial":220,"object":280,"goal":300,"10":520}


def digest(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def file_sha(path):
    with path.open('rb') as src:
        h=sha256()
        while part:=src.read(1024*1024):h.update(part)
    return h.hexdigest()


def write(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def registry():
    rows=[]
    for layout in [24,41]:
        for task in [0,4]:
            for suite,cap in MAX.items():
                cid=f"{suite}_t{task:02d}_i{layout:02d}"
                rows.append(dict(id=cid,suite=suite,task=task,layout=layout,horizon=cap,
                                 noise=int.from_bytes(sha256(("full-pi-scratch/"+cid).encode()).digest()[:4],"little")))
    return {"cases":rows,"source_sha256":"fb62184eaf98a88bbb4c565ed7b9e251c0dcd4d9d29daa2efc20a77729aac9ea",
            "qualification":"Prior public stock actions only; spatial0 layout21; outside training and the enrollment.",
            "reset":"Native LIBERO official initialization, fresh environment seeded zero then ten zero-arm/open-hand settle steps.",
            "evaluation":"Every checkpoint uses identical 16 task/layout starts and per-case noise seed. Actual reward is conjunction of official terminal BDDL predicates. Maximum horizons vary by suite. Nominal starts only."}


def start(port):
    rt=Path("/opt/aktok_recovery_sim")
    lib=rt/"LIBERO/libero/libero";cfg=ROOT/"native/cfg";cfg.mkdir(parents=True,exist_ok=True)
    values={"benchmark_root":lib,"bddl_files":lib/"bddl_files","init_states":lib/"init_files","assets":lib/"assets","datasets":rt/"LIBERO"}
    (cfg/"config.yaml").write_text(''.join(f'{k}: {v}\n' for k,v in values.items()))
    os.environ.update(LIBERO_CONFIG_PATH=str(cfg),MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",
                      PYTHONPATH=str(rt/"LIBERO")+os.pathsep+os.environ.get("PYTHONPATH",""))
    return Sim(port,str(rt/"venv/bin/python"),str(ROOT/"code/sim_server.py"),str(ROOT/f"logs/env_{port}.log"))


def signature(env,obs):
    return [env.fingerprint()]+[digest(obs[k]) for k in ("img","wrist","state")]


def terminal(env,obs):
    labels=env.replay_goals([])
    flags=labels["flags"][-1]
    assert flags and bool(all(flags))==bool(obs.get("done",False))
    return dict(goal=bool(all(flags)),clauses=labels["goals"],flags=flags)


def qualify(env):
    tape=ROOT/"native/sanity/positive.npz"
    with np.load(tape,allow_pickle=False) as data:
        obs=env.fresh_reset("spatial",0,21)
        initial=signature(env,obs);known=data["initial"].tolist()
        n=0
        for action in data["actions"]:
            obs=env.step(action);n+=1
            if obs["done"]: break
        outcome=terminal(env,obs)
        report=dict(**outcome,expected_goal=bool(data["success"]),actual_steps=n,expected_steps=len(data["actions"]),
                    initial=initial,expected_initial=known,initial_equal=[x==y for x,y in zip(initial,known)],
                    terminal_equal=[digest(obs[k])==v for k,v in zip(("img","wrist","state"),data["terminal"])],
                    source_sha256=str(data["source_sha256"]),qualification_only=True)
        assert outcome["goal"] and n==len(data["actions"]),report
        write(ROOT/"native/sanity/verified.json",report)


def run(env,policy,snapshot,row,receipt_sha,dirname):
    cap=row["horizon"];obs=env.fresh_reset(row["suite"],row["task"],row["layout"]);assert cap==obs["max_steps"] and row["layout"]<obs["n_init"]
    instruction=obs["task"];initial=signature(env,obs);policy.reset(instruction,row["noise"])
    prev=np.zeros(7,np.float32);trace={k:[] for k in ("q","a","requested","open","age","score","plans","time_s","frame_ticks","photos","front","wrist")}
    for tick in range(cap):
        if obs.get("done",False): break
        trace["q"].append(obs["state"].copy())
        for key,src in (("front","img"),("wrist","wrist")):trace[key].append(digest(obs[src]))
        if tick%12==0:
            trace["photos"].append(np.stack([np.asarray(Image.fromarray(obs[k]).resize((96,96),Image.Resampling.BILINEAR)) for k in ("img","wrist")]))
            trace["frame_ticks"].append(tick)
        t=time.perf_counter();a,log=policy.step(obs["img"],obs["wrist"],obs["state"],prev,tick)
        trace["time_s"].append(time.perf_counter()-t)
        a=np.asarray(a,dtype=np.float32);assert a.shape==(7,) and np.isfinite(a).all()
        if log["launch"]:
            trace["open"].append(tick);trace["plans"].append(np.array(log["plan"],np.float32,copy=True))
        trace["age"].append(log["age"]);trace["score"].append(float(log["score"]) if log["score"] is not None else np.nan)
        np.testing.assert_array_equal(a,trace["plans"][-1][log["age"]])
        trace["requested"].append(a.copy());applied=np.clip(a,-1.,1.)
        trace["a"].append(applied.copy());prev=applied.copy();obs=env.step(applied)
    trace["q"].append(obs["state"].copy())
    trace["photos"].append(np.stack([np.asarray(Image.fromarray(obs[k]).resize((96,96),Image.Resampling.BILINEAR)) for k in ("img","wrist")]))
    trace["frame_ticks"].append(len(trace["a"]))
    end=terminal(env,obs);dest=dirname/(row["id"]+".npz");tmp=dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**trace,initial=initial,final=signature(env,obs),goal=end["goal"],terminal_flags=end["flags"],clauses=json.dumps(end["clauses"]),instruction=instruction,
                            case=json.dumps(row),checkpoint=str(snapshot.relative_to(ROOT)),checkpoint_sha=receipt_sha)
    tmp.replace(dest)
    return file_sha(dest)


def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["register","qualify","score"]);p.add_argument("--snapshot",type=Path)
    p.add_argument("--port",type=int,default=33111);p.add_argument("--schedule",choices=("fixed","adaptive"));args=p.parse_args()
    natal=ROOT/"native";natal.mkdir(exist_ok=True);protocol=natal/"registration.json"
    frozen=registry()
    if not protocol.exists():write(protocol,frozen)
    assert json.loads(protocol.read_text())==frozen
    if args.mode=="register":return
    env=start(args.port)
    try:
        if args.mode=="qualify":qualify(env);return
        assert (natal/"sanity/verified.json").exists()
        from runtime import NativePolicy
        snapshot=args.snapshot.resolve();receipt=snapshot/"receipt.json";rch=file_sha(receipt)
        policy=NativePolicy.load(snapshot,root=ROOT,schedule=args.schedule)
        arm=snapshot.parent.name+("_at_"+args.schedule if args.schedule else "")
        dirname=natal/"trials"/arm/snapshot.name;dirname.mkdir(parents=True,exist_ok=True)
        files={}
        for row in frozen["cases"]:
            dest=dirname/(row["id"]+".npz")
            if dest.exists():
                with np.load(dest,allow_pickle=False) as d:
                    assert str(d['checkpoint_sha'])==rch and json.loads(str(d['case']))==row
                files[row["id"]]=file_sha(dest);continue
            t0=time.monotonic()
            files[row["id"]]=run(env,policy,snapshot,row,rch,dirname)
            print(snapshot.parent.name,snapshot.name,row["id"],"episode_seconds",round(time.monotonic()-t0,2),flush=True)
        write(dirname/"verified.json",dict(cases=len(files),checkpoint_sha=rch,registration=file_sha(protocol),files=files))
    finally:env.close()


if __name__=="__main__": main()
