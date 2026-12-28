"""Compare full-dimensional finite differences at matched physical times and speeds."""
import json
import sys
from pathlib import Path

import numpy as np


STEPS=(1,2,4,8)


def bends(x,idx,h):
    past=x[idx]-x[idx-h];future=x[idx+h]-x[idx]
    pn=np.linalg.norm(past,axis=1);fn=np.linalg.norm(future,axis=1)
    keep=(pn>0)&(fn>0)
    cosine=((past*future).sum(1)/np.maximum(pn*fn,1e-20)).clip(-1,1)
    angle=np.degrees(np.arccos(cosine))
    return angle,keep,pn,fn


def summarize(vals,good,mask):
    v=vals[mask&good]
    return dict(instants=int(mask.sum()),undefined=int((mask&~good).sum()),mean_degrees=float(v.mean()) if len(v) else None,
                median_degrees=float(np.median(v)) if len(v) else None)


def run(root):
    cases=json.loads((root/"protocol.json").read_text())["cases"];by_case={};audits={};example={}
    for case in cases:
        name=case["id"]
        with np.load(root/"capture"/(name+".npz")) as d:
            dt=float(d["solver_dt"]);seconds=d["seconds"];xyz=d["xyz"];fingers=d["finger"]
            middle=np.arange(max(STEPS),len(seconds)-max(STEPS))
            idx=middle[np.isclose(seconds[middle+8]-seconds[middle-8],16*dt,atol=1e-8,rtol=0.)]
            audits[name]=dict(solver_dt=dt,controls=int(d["replayed_controls"]),subframes=len(seconds),source_pose_max_mm=float(d["source_pose_max_mm"]),
                identical_source_rgb_ticks=int(d["source_images_equal"]),independent_solver_twins=bool(d["native_twins_exact"]),
                direct_render_vs_native_image_mae=float(d["render_vs_observation_mae"]))
        rows=by_case[name]={};physical={h:bends(xyz,idx,h) for h in STEPS}
        still=np.ones(len(idx),bool)
        for h,(angle,good,left,right) in physical.items():still&=good&(angle<10)&(np.minimum(left,right)/(h*dt)>.040)
        aperture=np.abs(fingers[:,0]-fingers[:,1])
        masks=dict(all=np.ones(len(idx),bool),moving_straight=still,
                   moving_fingers=np.abs(aperture[idx+8]-aperture[idx-8])/(16*dt)>.01)
        for h,(angle,good,_,_) in physical.items():
            for group,mask in masks.items():rows[f"hand/{group}/{h}"]=summarize(angle,good,mask)
        if name==cases[0]["id"]:example.update(time=seconds[idx],mask=still,hand=physical[1][0],xyz=xyz[idx])
        for arm in ("dino","ordered","static"):
            with np.load(root/"features"/arm/(name+".npz")) as ff:
                for prec in ("fp32","bf16"):
                    v=ff[prec].astype("f")
                    assert v.shape==(len(seconds),13056 if arm=="dino" else 2304)
                    for h in STEPS:
                        angle,good,_,_=bends(v,idx,h)
                        for group,mask in masks.items():rows[f"{arm}/{prec}/{group}/{h}"]=summarize(angle,good,mask)
                        if name==cases[0]["id"] and h==1 and prec=="fp32":example[arm]=np.where(good,angle,np.nan)
    results={}
    for key in next(iter(by_case.values())):
        available=[s[key] for s in by_case.values()];means=[a["mean_degrees"] for a in available if a["mean_degrees"] is not None]
        results[key]=dict(episodes=len(means),instants=sum(e["instants"] for e in available),undefined=sum(e["undefined"] for e in available),
                          mean_episode_degrees=float(np.mean(means)) if means else None)
    paired={};rng=np.random.default_rng(839)
    for prec in ("fp32","bf16"):
        for group in ("moving_straight","all","moving_fingers"):
            for h in STEPS:
                for left,right in (("ordered","static"),("ordered","dino"),("static","dino")):
                    task_means={}
                    for c in cases:
                        v=by_case[c["id"]];x,y=(v[f"{a}/{prec}/{group}/{h}"]["mean_degrees"] for a in (left,right))
                        if x is not None and y is not None:task_means.setdefault(f"{c['suite']}/{c['task']}",[]).append(x-y)
                    a=np.array([np.mean(x) for x in task_means.values()])
                    if len(a):
                        bs=rng.choice(a,(5000,len(a))).mean(1)
                        paired[f"{left}-{right}/{prec}/{group}/{h}"]=dict(tasks=len(a),mean_degrees=float(a.mean()),interval_degrees=np.quantile(bs,[.025,.975]).tolist())
    assert len(by_case)==16 and all(v["independent_solver_twins"] for v in audits.values())
    record=dict(audits=audits,solver_steps=STEPS,arm_summary=results,paired=paired,by_case=by_case,example_case=cases[0]["id"])
    out=root/"scores.json";tmp=out.with_suffix(".part");tmp.write_text(json.dumps(record,indent=2,allow_nan=False));tmp.replace(out)
    np.savez_compressed(root/"plot_case.npz",**example)
    print("Eligible moving instants",results["hand/moving_straight/1"],flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
