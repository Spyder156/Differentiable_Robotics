"""Compare actual motion, free-flight turning and grasp transitions of the matched cameras."""
from collections import defaultdict
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("raw","ema","v1c")
BANDS = (.04,.12,.30,np.inf)
HZ = 20


def read(path):
    with np.load(path) as f:
        arm, seed = str(f["actor"]).split("_")
        q = np.concatenate([f["q"], f["end_state"][None]])
        hit = f["finger"].any(axis=(1,2)) | f["fixed_finger"].any(axis=(1,2))
        ii = f["terminals"]
        lifts = (f["grasp"][:,ii] & (f["rise"][:,ii] >= .025)).any(1)
        c = f["a"][:,6]
        close = np.flatnonzero((c>0) & np.r_[True,c[:-1]<=0])
        lift = np.flatnonzero(lifts)
        onset = int(lift[0]) if len(lift) else None
        last_close = close[close<onset] if onset is not None else []
        return ((str(f["exposure"]),str(f["suite"]),int(f["task"]),int(f["init"]),int(seed)),arm,
            dict(q=q.astype("d"),contact=hit,targets=len(ii),lift=onset,
            close_to_lift=(onset-int(last_close[-1]))/HZ if len(last_close) else None,
            start=f["start"].tolist()))


def aligned(paths, stride):
    limit=min(len(v["q"]) for v in paths.values())
    estimates={}
    for arm,r in paths.items():
        q=r["q"][:limit:stride]
        delta=np.diff(q[:,:3],axis=0);v=delta*(HZ/stride);speed=np.linalg.norm(v,axis=1)
        n=len(delta)-1
        safe=np.ones(n,bool)
        for offset in range(2*stride+1):
            safe &= ~r["contact"][np.arange(n)*stride+offset]
        tangent=v/np.maximum(speed[:,None],1e-12)
        angle=np.degrees(np.arccos(np.clip(np.sum(tangent[1:]*tangent[:-1],axis=1),-1,1)))
        mid=(speed[:-1]+speed[1:])/2
        band=np.searchsorted(BANDS,mid,side="right")-1
        valid=safe&(np.minimum(speed[:-1],speed[1:])>=.04)
        estimates[arm]=dict(angle=angle,band=band,valid=valid,speed=speed,
            aperture_speed=np.abs(np.diff(np.abs(q[:,6]-q[:,7])))*(HZ/stride)*1000)
    match=np.logical_and.reduce([v["valid"] for v in estimates.values()])
    for arm in ARMS[1:]:
        match &= estimates[arm]["band"]==estimates[ARMS[0]]["band"]
    R={arm:dict(peak_hand_speed_mm_s=float(1000*np.quantile(e["speed"],.95)),
                peak_jaw_speed_mm_s=float(np.quantile(e["aperture_speed"],.95)),
                moving_fraction=float(np.mean(e["speed"]>=.04))) for arm,e in estimates.items()}
    count=int(np.sum(match))
    for arm,e in estimates.items():
        if count>=3:R[arm]["free_turn_deg"]=float(np.median(e["angle"][match]))
    return R,count


def summarize(rows,key):
    eligible=[v for v in rows if all(key in v["summary"][a] for a in ARMS)]
    if not eligible:return dict(paired_cases=0)
    per_task=defaultdict(list)
    for r in eligible:per_task[r["id"][1:3]].append([r["summary"][a][key] for a in ARMS])
    means=np.stack([np.mean(task,axis=0) for task in per_task.values()])
    res=dict(paired_cases=len(eligible),tasks=len(means),average_case_value=dict(zip(ARMS,means.mean(0).tolist())))
    for i,name in enumerate(("raw","ema")):
        delta=means[:,2]-means[:,i]
        boot=np.random.default_rng(906).choice(delta,(3000,len(delta))).mean(1)
        res["v1c_minus_"+name]=dict(delta=float(delta.mean()),interval=np.quantile(boot,[.025,.975]).tolist())
    return res


def run(root):
    source=root/"actor/contrast"
    records=defaultdict(dict)
    for p in sorted((source/"native").glob("*.npz")):
        key,arm,x=read(p);records[key][arm]=x
    assert len(records)==240 and all(set(v)==set(ARMS) for v in records.values())
    result={}
    for stride in (1,2):
        rows=[]
        for key,series in records.items():
            assert all(series[a]["start"]==series[ARMS[0]]["start"] for a in ARMS)
            summary,n=aligned(series,stride)
            if all(v["close_to_lift"] is not None for v in series.values()):
                for a,v in series.items():summary[a]["seconds_last_close_to_first_held_lift"]=v["close_to_lift"]
            rows.append(dict(id=key,summary=summary,common_moving_instants=n))
        for exposure in ("familiar","unseen"):
            group=[v for v in rows if v["id"][0]==exposure]
            result[f"{HZ//stride}Hz/{exposure}"]=dict(cases=len(group),trials=len(group)*3,
                comparable_moving_instants=sum(v["common_moving_instants"] for v in group),
                fields={k:summarize(group,k) for k in ("free_turn_deg","peak_hand_speed_mm_s","peak_jaw_speed_mm_s","moving_fraction","seconds_last_close_to_first_held_lift")})
    manifest=source/"verification/native.sha256"
    result["design"]=dict(exploratory=True,producer_manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        source="All 720 native camera comparison trajectories. Three camera policies share each measured start. Their trajectories are clipped at the first episode end in the triplet.",
        free_turn="Median angle between successive measured hand displacement vectors across corresponding control ticks. All three cameras must have zero recorded finger contact with every observed movable object and fixed fixture throughout both intervals, both individual speeds >=40 mm/s, and average speed in the same prespecified 40–120, 120–300, or 300+ mm/s band. Require three matched instants per trial. Repeat at 10 Hz without interpolating.",
        speed="Within each matched physical horizon, the 95th percentile of actual hand speed and absolute measured finger-aperture speed, then average across trials within task and equally across tasks.",
        event="Last requested closure to first named, currently grasped object at least 25 mm above the reset height. Only matched triplets in which all three achieved the event. This outcome-conditioned interval is descriptive.",
        interval="Equal-task paired bootstrap, fixed training seeds. Free-space angles include purposeful redirection. No claim of a physical derivative or unnecessary jitter follows from a smaller turn alone.")
    p=root/"realized_motion.json";p.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    run(Path(sys.argv[1]))

