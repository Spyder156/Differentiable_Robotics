"""Continue only the terminal policy updates on the two frozen full-capacity ACT executors."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from credit import apply
from engine import load, read, stored, subset
from fit import R, dump, sha, weights
from physical import collect, init_pool
from wide import executor_digest


ROOT=R/"volume"
ARMS=("native_return","geometry_return")
DOSES=(0,160,1280)
GROUP=8
BC_STEP=40000
SUITES=("spatial","object","goal","10")


def hash_id(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sealed(path, data):
    if path.exists() and read(path)!=data:
        raise ValueError(f"Frozen record changed at {path}")
    dump(path,data)


def enroll():
    sources=read(R/"registry/source_starts.json")["cases"]
    if len(sources)!=160:
        raise ValueError("Expected all 160 enrolled source states")
    schedule=[]
    for wave in range(8):
        suites=[]
        for name in SUITES:
            cases=[c for c in sources if c["suite"]==name]
            cases.sort(key=lambda c:hash_id(f"volume-source-order/{wave}/{c['id']}"))
            suites.append([dict(c, noise=int(hash_id(f"volume-source-noise/{wave}/{c['id']}")[:8],16))
                           for c in cases])
        batch=[c for mixed in zip(*suites,strict=True) for c in mixed]
        if len({c["id"] for c in batch})!=160:
            raise ValueError("Source case repeated within a pass")
        schedule.append(batch)
    held=[]
    for layout in (6,38):
        for c in read(R/"registry/held.json")["cases"]:
            if c["layout"]==17:
                cid=f"{c['suite']}_t{c['task']:02d}_i{layout:02d}"
                held.append(dict(c,id=cid,layout=layout,noise=int(hash_id(f"volume-held/{cid}")[:8],16)))
    if len(held)!=80 or {c["id"] for c in held}&{c["id"] for c in sources}:
        raise ValueError("Invalid held cohort")
    sealed(ROOT/"enrollment.json",dict(source=schedule,held=held))
    return schedule,held


def seconds_per_case(arm,role):
    registry="source_starts.json" if role=="source" else "held.json"
    roster=read(R/"registry"/registry)["cases"]
    if role=="source":
        roster=[c for c in roster if c["layout"]==3]
    rows=[read(R/"runs"/role/arm/"2500"/(c["id"]+".json")) for c in roster]
    return sum(max(float(r["native_wall_seconds"]) for r in rows[i:i+GROUP])
               for i in range(0,len(rows),GROUP))/len(rows)


def ensure_time():
    if (R/"drain").exists():
        raise SystemExit("Rental is draining")


def acquire(model, rows, engines, pool, wave, role, out, version, goals):
    ensure_time()
    out.mkdir(parents=True,exist_ok=True)
    missing=[]
    for c in rows:
        mark=out/(c["id"]+".json")
        if mark.exists():
            r=read(mark)
            if r["checkpoint_sha256"]!=version or r["noise"]!=c["noise"] or sha(mark.with_suffix(".npz"))!=r["raw_sha256"]:
                raise ValueError(f"Historical behavior or raw trace mismatch at {mark}")
        else:
            missing.append(c)
    if missing:
        collect(model,missing,engines[:len(missing)],pool,wave,role,out,version,goals)


def train(arm,schedule,engines,pool,goals):
    base=R/"models"/f"{arm}_{BC_STEP}.pt"
    if sha(base)!=read(base.with_suffix(".json"))["sha256"]:
        raise ValueError("Unverified full-size parent")
    model=load(base)
    motor=executor_digest(model)
    optimizer=torch.optim.AdamW(model.return_params(),lr=3e-4,weight_decay=0)
    parent_state=R/"return"/f"{arm}_{BC_STEP}"/"group_32.pt"
    if sha(parent_state)!=read(parent_state.with_suffix(".json"))["after"]:
        raise ValueError("Final primary optimizer did not match its receipt")
    optimizer.load_state_dict(torch.load(parent_state,map_location="cpu",weights_only=True)["opt"])
    version=sha(base)
    snapshots={0:base}
    ledger=ROOT/"updates"/arm
    ledger.mkdir(parents=True,exist_ok=True)
    for wave,entries in enumerate(schedule):
        out=ROOT/"runs/source"/arm/f"pass{wave}"
        for i in range(0,len(entries),GROUP):
            rows=entries[i:i+GROUP]
            volume=wave*len(entries)+i+GROUP
            mark=ledger/f"episodes_{volume:04d}.json"
            saved=mark.with_suffix(".pt")
            if mark.exists():
                receipt=read(mark)
                if receipt["before"]!=version or receipt["after"]!=sha(saved):
                    raise ValueError("Resume path no longer matches original behavior")
                state=torch.load(saved,map_location="cpu",weights_only=True)
                model.load_state_dict(state["delta"],strict=False)
                optimizer.load_state_dict(state["optimizer"])
                version=receipt["after"]
            else:
                acquire(model,rows,engines,pool,3+wave,"source",out,version,goals)
                batch=[stored(out,c) for c in rows]
                stats=apply(model,batch,optimizer)
                weights(saved,dict(delta=subset(model),optimizer=optimizer.state_dict()))
                after=sha(saved)
                dump(mark,dict(before=version,after=after,volume=volume,case_ids=[c["id"] for c in rows],
                               pass_index=wave,**stats))
                version=after
            if volume in DOSES:
                name=ROOT/"models"/f"{arm}_{volume}.pt"
                if executor_digest(model)!=motor:
                    raise ValueError("Terminal update changed the conditional deterministic executor")
                if not name.with_suffix(".json").exists():
                    weights(name,dict(arm=arm,state={k:v.cpu() for k,v in model.state_dict().items()},
                                      step=BC_STEP,seed=11))
                    dump(name.with_suffix(".json"),dict(sha256=sha(name),parent=sha(base),updates=volume//GROUP,
                         source_episodes=volume,conditional_executor=motor,behavior_version=version))
                receipt=read(name.with_suffix(".json"))
                if receipt["behavior_version"]!=version or sha(name)!=receipt["sha256"]:
                    raise ValueError("Sealed terminal checkpoint changed")
                snapshots[volume]=name
    return snapshots


def run(drain_at):
    for folder in ("logs","profiles","models"):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    schedule,held=enroll()
    if (ROOT/"native_complete.json").exists():
        return
    while not (R/"warm/native_complete.json").is_file():
        if time.time()>=drain_at-2700 or (R/"drain").exists():
            dump(ROOT/"native_complete.json",dict(status="skipped",reason="Earlier scheduled study did not finish before the admission deadline"))
            return
        time.sleep(30)
    # Account for typical storage/transitions, then retain another 45 minutes before predrain.
    estimate=1.30*sum(1280*seconds_per_case(a,"source")+240*seconds_per_case(a,"held") for a in ARMS)+900
    admission=ROOT/"admission.json"
    if not admission.exists():
        dump(admission,dict(admitted=time.time()+estimate+2700<drain_at,estimate_seconds=estimate,
                            seconds_to_predrain=drain_at-time.time(),margin_seconds=2700))
    if not read(admission)["admitted"]:
        dump(ROOT/"native_complete.json",dict(status="skipped",reason="Full registered comparison does not fit before predrain",admission=read(admission)))
        return
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    goals=read(R/"stats.json")["goals"]
    pool,engines=init_pool(GROUP,base_port=33900,evidence_root=ROOT)
    try:
        paths={a:train(a,schedule,engines,pool,goals) for a in ARMS}
        locked={f"{arm}_{dose}":sha(paths[arm][dose]) for arm in ARMS for dose in DOSES}
        sealed(ROOT/"weights_locked.json",dict(weights=locked,enrollment=sha(ROOT/"enrollment.json"),
                                               protocol=sha(ROOT/"code/volume_protocol.json")))
        for dose in DOSES:
            for arm in ARMS:
                model=load(paths[arm][dose])
                for i in range(0,len(held),GROUP):
                    acquire(model,held[i:i+GROUP],engines,pool,2,"volume_held",
                            ROOT/"runs/held"/arm/str(dose),locked[f"{arm}_{dose}"],goals)
                del model
                torch.cuda.empty_cache()
        dump(ROOT/"native_complete.json",dict(status="complete",source=2560,held=480,
                                              weight_lock_sha256=sha(ROOT/"weights_locked.json")))
    finally:
        list(pool.map(lambda sim:sim.close(),engines))
        pool.shutdown()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drain-at",required=True,type=float)
    run(p.parse_args().drain_at)
