"""Test frozen, full-dimensional event geometry across held-out instructions."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np


PROTOCOL = Path(__file__).with_name("turn_transfer_protocol.json")


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-10)


def movement(q, ticks):
    slot = q[ticks]
    aperture = np.abs(slot[:, 6:8]).sum(1, keepdims=True)
    return np.diff(np.column_stack((slot[:, :3] / .05, aperture / .02)), axis=0)


def directions(x):
    previous, current = map(unit, np.diff(x.astype(np.float64), axis=0))
    return {"turn": unit(current - previous), "velocity": current,
            "bend": np.array([np.linalg.norm(current - previous)])}


def extract(path):
    with np.load(path) as f:
        terms = f["terminals"]
        if not len(terms):
            return "no_named_target", None
        held = f["grasp"][:,terms] & (f["rise"][:,terms] >= .025)
        cross = np.flatnonzero(held.any(1))
        if not len(cross):
            return "no_held_lift", None
        launches = f["launch"]
        assert np.array_equal(launches, np.arange(0, int(f["steps"]), 10))
        event = np.searchsorted(launches, cross[0])
        if event >= len(launches) or not held[launches[event]].any():
            return "no_supported_query", None
        controls = np.flatnonzero((launches <= cross[0]-10) & (launches >= 20))
        if not len(controls) or event < 2:
            return "no_eligible_control", None
        q = f["q"].astype(np.float64)
        def state(i):
            return movement(q, launches[i-2:i+1])
        actual = state(event)
        dist = [np.linalg.norm(state(i)-actual) for i in controls]
        control = int(controls[np.argmin(dist)])
        z = f["z"][launches]
        memory = f["memory"][:,-1]
        # Keep camera and actor inputs in their native units and common per-fit coordinate system.
        features = {}
        for name, stream in (("visual",z),("mixed",memory)):
            for key in ("turn","velocity","bend"):
                features[name+"_"+key] = tuple(directions(stream[i-2:i+1])[key] for i in (event,control))
        features["kinematics"] = (actual.ravel(),state(control).ravel())
        names = f["objects"][terms[held[launches[event]]]]
        objects = sorted({re.sub(r"_\d+$","", str(obj)) for obj in names})
        return "eligible", dict(task=f"{str(f['suite'])}/{int(f['task'])}",seed=int(path.stem.split("_")[-1]),
            actor=str(f["actor"]).rsplit("_",1)[0], start=int(f["init"]), event_tick=int(launches[event]),control_tick=int(launches[control]),
            first_lift_tick=int(cross[0]),objects=objects,match_distance=float(min(dist)),
            hand_change_difference_mm=float(50*np.linalg.norm((actual-state(control))[:,:3])),
            jaw_change_difference_mm=float(20*np.linalg.norm((actual-state(control))[:,3])),features=features)


def mean_diff(source, feature):
    by_task = defaultdict(list)
    for row in source:
        a,b = row["features"][feature]
        by_task[row["task"]].append(a-b)
    return unit(np.mean([np.mean(v,axis=0) for v in by_task.values()],axis=0))


def quant(x):
    return np.quantile(x,[.025,.975]).tolist()


def score_set(rows, omit_object):
    keys = list(rows[0]["features"])
    per_task = defaultdict(lambda: defaultdict(list))
    per_seed = defaultdict(lambda: defaultdict(list))
    evidence = []
    cache = {}
    for row in rows:
        blocked = tuple(row["objects"]) if omit_object else ()
        k = (row["seed"],row["task"],blocked)
        if k not in cache:
            source=[r for r in rows if r["seed"]==row["seed"] and r["task"]!=row["task"]
                    and not set(r["objects"]).intersection(blocked)]
            count=len({s["task"] for s in source})
            cache[k]=(count, {key:mean_diff(source,key) for key in keys} if count else {})
        nt, centers = cache[k]
        if not nt:
            continue
        scores = {}
        for feat in keys:
            pos,neg=row["features"][feat]
            margin=float(np.dot(centers[feat],pos-neg))
            correct=.5 if abs(margin)<=1e-12 else float(margin>0)
            scores[feat]=dict(margin=margin,correct=correct)
            per_task[row["task"]][feat].append(correct)
            per_seed[row["seed"]][feat].append(correct)
        evidence.append(dict(task=row["task"],start=row["start"],seed=row["seed"],training_instructions=nt,scores=scores))
    tasks=sorted(per_task)
    samples=np.random.default_rng(1091).integers(0,len(tasks),(10000,len(tasks)))
    means={k:np.array([np.mean(per_task[t][k]) for t in tasks]) for k in keys}
    stats={k:dict(task_macro=float(a.mean()),task_interval=quant(a[samples].mean(1)),
                  per_seed={s:float(np.mean(v[k])) for s,v in per_seed.items()}) for k,a in means.items()}
    diffs={}
    for a,b in (("mixed_turn","visual_turn"),("mixed_turn","mixed_velocity"),("mixed_turn","mixed_bend"),("mixed_turn","kinematics")):
        d=means[a]-means[b]
        diffs[a+"-"+b]=dict(difference=float(d.mean()),task_interval=quant(d[samples].mean(1)))
    return dict(eligible=len(evidence),tasks=len(tasks),rates=stats,contrasts=diffs),evidence


def run(root):
    dest=root/"turn_transfer"
    dest.mkdir(exist_ok=True)
    protocol=json.loads(PROTOCOL.read_text())
    plan=protocol["sample"]
    cases=Counter()
    eligible=[]
    hashes={}
    for suite, task, start, seed, actor in product(plan["suites"],plan["task_ids"],plan["starts"],plan["seeds"],plan["actors"]):
        p=root/"actor/native"/f"{suite}_t{task:02d}_i{start:02d}_{actor}_{seed}.npz"
        with p.open("rb") as f:hashes[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
        status,row=extract(p)
        cases[actor+"/"+status]+=1
        if row:
            assert row["actor"]==actor and row["seed"]==seed
            eligible.append(row)
    assert len(hashes)==plan["files"]
    out={}; details={}
    for actor in plan["actors"]:
        rows=[r for r in eligible if r["actor"]==actor]
        for omit,label in ((False,"held_out_instruction"),(True,"held_out_instruction_and_object")):
            out[actor+"/"+label],details[actor+"/"+label]=score_set(rows,omit)
    def write(name,data):
        path=dest/name
        tmp=path.with_suffix(".part")
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
        tmp.replace(path)
    write("protocol.json",protocol)
    write("source_digests.json",hashes)
    write("cases.json",[{k:v for k,v in row.items() if k!="features"} for row in eligible])
    write("predictions.json",details)
    write("scores.json",dict(source_episodes=len(hashes),eligibility=dict(cases),groups=out,
           protocol=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
           scoring_code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(json.dumps({k:{f:round(d["task_macro"],3) for f,d in v["rates"].items()} for k,v in out.items()}))


if __name__=="__main__":
    run(Path(sys.argv[1]))

