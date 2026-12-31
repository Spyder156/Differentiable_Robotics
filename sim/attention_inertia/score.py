"""Verify matched native starts and summarize the two preregistered encoder experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for blob in iter(lambda:f.read(1<<20),b""):h.update(blob)
    return h.hexdigest()

def cluster(delta,groups):
    delta=np.asarray(delta,dtype=float);groups=np.asarray(groups);names=np.unique(groups)
    sums=np.array([delta[groups==task].sum() for task in names])
    counts=np.array([(groups==task).sum() for task in names])
    rng=np.random.default_rng(7125)
    draw=rng.integers(len(names),size=(10000,len(names)))
    dist=sums[draw].sum(1)/counts[draw].sum(1)
    return dict(mean_pp=100*float(delta.mean()),interval95_pp=(100*np.quantile(dist,[.025,.975])).tolist())

def score(root,expert):
    protocol=json.loads((root/"protocol.json").read_text())
    manifest=json.loads((root/"native_complete.json").read_text());out=root/"native"
    modes=("stock","current","state","turn") if expert else ("stock","frozen","joint")
    allowed=set(protocol["source_ids" if expert else "source_public_ids"])
    cases=[];totals={}
    layouts=(12,40) if expert else (17,38,46)
    tasks=range(10) if expert else (0,8)
    files={}
    for suite in ("spatial","object","goal","10"):
        for task in tasks:
            for layout in layouts:
                name=f"{suite}_{task}_{layout}";initial=None;rows={}
                for mode in modes:
                    path=out/f"{name}_{mode}.npz"
                    if not path.exists():
                        alias=json.loads(path.with_suffix(".alias").read_text())
                        path=out/alias["source"]
                        if path.name!=f"{name}_stock.npz":raise ValueError(path)
                    with np.load(path) as z:
                        if initial is None:initial=z["initial"].tolist()
                        if z["initial"].tolist()!=initial:raise ValueError(f"{path} mismatched reset")
                        goal=bool(z["success"]);commands=len(z["actions"]);calls=len(z["ticks"])
                        if not np.array_equal(z["ticks"],np.arange(0,commands,8)):raise ValueError(path)
                        if not np.array_equal(z["actions"],np.concatenate(z["plans"][:,:8])[:commands]):raise ValueError(path)
                        seen=int(z["task_id"]) in allowed
                        latency=z["motor_ms"] if expert else 1000*z["motor_seconds"]
                        obs_latency=z["vision_ms"] if expert else 1000*z["observer_seconds"]
                        rows[mode]=dict(goal=goal,steps=commands,calls=calls,median_motor_ms=float(np.median(latency[1:])),median_observer_ms=float(np.median(obs_latency[1:])),trajectory=hashlib.sha256(z["actions"].tobytes()).hexdigest())
                    files[path.name]=sha(path)
                cases.append(dict(key=name,suite=suite,task=task,layout=layout,source_instruction=seen,arms=rows))
    if len(cases)!=manifest["starts"]:raise ValueError("Wrong roster length")
    for label,subset in (("all",cases),("source",[r for r in cases if r["source_instruction"]]),("held",[r for r in cases if not r["source_instruction"]])):
        arms={};groups=[f'{r["suite"]}/{r["task"]}' for r in subset]
        for mode in modes:
            vals=[r["arms"][mode] for r in subset]
            delta=[int(v["goal"])-int(r["arms"]["stock"]["goal"]) for r,v in zip(subset,vals)]
            arms[mode]=dict(goals=sum(v["goal"] for v in vals),calls=sum(v["calls"] for v in vals),controls=sum(v["steps"] for v in vals),rescued=delta.count(1),lost=delta.count(-1),paired=cluster(delta,groups),changed_actions=sum(v["trajectory"]!=r["arms"]["stock"]["trajectory"] for r,v in zip(subset,vals)),median_observer_ms=float(np.median([v["median_observer_ms"] for v in vals])))
        totals[label]=dict(n=len(subset),arms=arms)
    scores=dict(protocol=sha(root/"protocol.json"),starts=len(cases),results=totals,cases=cases,verified_files=files)
    dest=root/"native_scores.json";dest.write_text(json.dumps(scores,indent=2))
    print(json.dumps(totals["all"],indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--expert",action="store_true");a=p.parse_args();score(a.root,a.expert)
