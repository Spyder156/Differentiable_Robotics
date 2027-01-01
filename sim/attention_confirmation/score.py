"""Validate every physical action in the registered confirmation, then form paired contrasts."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path("/media/raghav/HardDrive1/ActionTokenisation/attention_confirmation")
PRIMARY=("stock","frozen_025","joint_050","joint_025","frozen_050")
SEEDS=("stock","frozen_22","joint_22","frozen_33","joint_33")
CAMERA=tuple(f"camera_{b}_{h}" for b in ("dino","inertia") for h in ("current","history"))
SOURCE={34,37,38,35,31,32,24,22,26,23,21,28,19,17,14,12,18,15}

def read(path):
    with np.load(path) as z:
        a=z["actions"];ticks=z["ticks"];plans=z["plans"]
        if not np.array_equal(ticks,np.arange(0,len(a),8)):raise ValueError(f"Cadence changed: {path}")
        if not np.array_equal(np.concatenate(plans[:,:8])[:len(a)],a):raise ValueError(f"Recorded plan/action mismatch: {path}")
        if not len(a) or len(a)>int(z["horizon"]) or not np.isfinite(a).all():raise ValueError(f"Invalid command trace: {path}")
        return dict(goal=int(z["success"]),controls=len(a),calls=len(ticks),initial=z["initial"].tolist(),
                    first_proposal_sha=hashlib.sha256(z["base"][0].tobytes()).hexdigest(),
                    task=int(z["task_id"]),prompt=str(z["prompt"]),tape=hashlib.sha256(a.tobytes()).hexdigest(),
                    mean_motor_ms=float(1000*z["motor_seconds"][1:].mean()),mean_observer_ms=float(1000*z["observer_seconds"][1:].mean()))

def pair(rows,a,b):
    x=np.array([r["arms"][a]["goal"]-r["arms"][b]["goal"] for r in rows])
    group=np.array([r["key"].rsplit("_",1)[0] for r in rows])
    names=np.unique(group);count=np.array([x[group==g].sum() for g in names]);sizes=np.array([(group==g).sum() for g in names])
    rng=np.random.default_rng(41);idx=rng.integers(len(names),size=(10000,len(names)))
    boot=count[idx].sum(1)/sizes[idx].sum(1)
    return dict(rescued=int((x>0).sum()),lost=int((x<0).sum()),net=int(x.sum()),mean_pp=float(100*x.mean()),
                paired95_pp=(100*np.quantile(boot,[.025,.975])).tolist(),rescued_cases=[r["key"] for r,d in zip(rows,x) if d>0],lost_cases=[r["key"] for r,d in zip(rows,x) if d<0])

def summary(rows,modes,pairs):
    out={}
    groups={"all":rows,"source":[r for r in rows if r["seen"]],"held":[r for r in rows if not r["seen"]]}
    groups.update({suite:[r for r in rows if r["suite"]==suite] for suite in ("spatial","object","goal","10")})
    for panel,rs in groups.items():
        out[panel]=dict(n=len(rs),arms={a:dict(goals=sum(r["arms"][a]["goal"] for r in rs),calls=sum(r["arms"][a]["calls"] for r in rs),controls=sum(r["arms"][a]["controls"] for r in rs),median_observer_ms=float(np.median([r["arms"][a]["mean_observer_ms"] for r in rs]))) for a in modes},pairs={a+"_vs_"+b:pair(rs,a,b) for a,b in pairs})
    return out

def grade():
    raw=ROOT/"native";records=[]
    for layout in (6,21,35,48,31):
        modes=SEEDS if layout==31 else PRIMARY+(CAMERA if layout in (6,48) else ())
        for suite in ("spatial","object","goal","10"):
            for task in range(10):
                name=f"{suite}_{task}_{layout}";arms={};sig=None
                for mode in modes:
                    path=raw/f"{name}_{mode}.npz"
                    if not path.exists():
                        alias=json.loads(path.with_suffix(".alias").read_text());assert alias["source"]==f"{name}_stock.npz";path=raw/alias["source"]
                    info=read(path)
                    if sig is None:sig=info["initial"]
                    assert sig==info.pop("initial"),path
                    arms[mode]=info
                records.append(dict(key=name,layout=layout,suite=suite,seen=arms["stock"]["task"] in SOURCE,arms=arms))
    primary=[r for r in records if r["layout"]!=31];camera=[r for r in primary if r["layout"] in (6,48)];rep=[r for r in records if r["layout"]==31]
    contrasts=[("joint_050","stock"),("frozen_025","stock"),("joint_050","frozen_025"),("joint_050","frozen_050"),("joint_025","frozen_025")]
    cams=[("camera_inertia_history","camera_dino_history"),("camera_inertia_current","camera_dino_current"),("camera_inertia_history","camera_inertia_current"),("camera_dino_history","camera_dino_current"),("camera_inertia_history","stock")]
    seed_pairs=[(mode,"stock") for mode in SEEDS[1:]]+[("joint_22","frozen_22"),("joint_33","frozen_33")]
    res=dict(primary=summary(primary,PRIMARY,contrasts),cameras=summary(camera,("stock",*CAMERA),cams),seeds=summary(rep,SEEDS,seed_pairs),records=records)
    res["first_proposal_parity"]={mode:dict(total=sum(mode in r["arms"] for r in records),same=sum(r["arms"][mode]["first_proposal_sha"]==r["arms"]["stock"]["first_proposal_sha"] for r in records if mode in r["arms"])) for mode in (*PRIMARY,*CAMERA,*SEEDS[1:])}
    tmp=ROOT/"scores.part";tmp.write_text(json.dumps(res,allow_nan=False,indent=2));tmp.replace(ROOT/"scores.json")
    for key in ("primary","cameras","seeds"):print(key,{a:x["goals"] for a,x in res[key]["all"]["arms"].items()})

if __name__=="__main__":grade()
