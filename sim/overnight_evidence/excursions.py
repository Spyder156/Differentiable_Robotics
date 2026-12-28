"""Quantify how large the physical manipulation actually was and test the small-change subset."""
import collections,json
import numpy as np
from pathlib import Path
from bank import R
from report import diff
from train import savejson

def read(f):
    with np.load(f) as x:
        j=int(x["truth_target"]);return {k:x[k] for k in ("ticks","ref_close","ref_grasp","decision","truth_positions","truth_target","truth_objects","truth_grasp")}
def main():
    rows=[json.loads(v) for v in (R/"manifest.jsonl").read_text().splitlines()]
    inventory=json.loads((R/"physics_inventory.json").read_text());ids={p["id"]:p for p in inventory["pairs"]}
    groups=collections.defaultdict(list);metrics=[];summ={}
    for r in rows:groups[r["group"]].append(r)
    for group,gg in groups.items():
        ref=next(v for v in gg if v["mode"]=="nominal");folder=R/"data"/ref["split"];base=read(folder/(ref["id"]+".npz"))
        for v in gg:
            if v["mode"]=="nominal":continue
            b=read(folder/(v["id"]+".npz"));t,ii,jj=np.intersect1d(base["ticks"],b["ticks"],return_indices=True);ix=int(b["truth_target"])
            assert np.array_equal(base["truth_objects"],b["truth_objects"])
            z=1000*(b["truth_positions"][jj]-base["truth_positions"][ii]);idx=np.flatnonzero(t<=b["decision"])[-1];others=np.arange(len(b["truth_objects"]))!=ix
            last=z[idx,ix];xy=np.linalg.norm(z[:idx+1,ix,:2],axis=1);d=np.linalg.norm(z[:idx+1,ix],axis=1)
            o=np.linalg.norm(z[:idx+1,others],axis=2) if others.any() else np.zeros((1,1))
            metrics.append(dict(id=v["id"],ref=ref["id"],split=v["split"],mode=v["mode"],task=v["task_name"],opposite=ids[v["id"]]["opposite"],
                peak_relative_xy_mm=float(xy.max()),peak_relative_xyz_mm=float(d.max()),decision_relative_xyz_mm=float(np.linalg.norm(last)),
                decision_relative_xy_mm=float(np.linalg.norm(last[:2])),decision_relative_z_mm=float(last[2]),other_object_peak_mm=float(o.max())))
    thresholds=(10,25,50,100,250)
    for sp in ("train","validation","newlayout","newtask"):
        for mode in ("offset_near","offset_far","slick","slip"):
            g=[r for r in metrics if r["split"]==sp and r["mode"]==mode]
            summ[sp+"/"+mode]=dict(n=len(g),n_opposite=sum(r["opposite"] for r in g),peak_xy_q=np.quantile([r["peak_relative_xy_mm"] for r in g],[.1,.5,.9]).tolist(),
                peak_3d_q=np.quantile([r["peak_relative_xyz_mm"] for r in g],[.1,.5,.9]).tolist(),
                huge_over_250mm=sum(r["peak_relative_xy_mm"]>250 for r in g),other_object_over_10mm=sum(r["other_object_peak_mm"]>10 for r in g))
    effects={}
    for split in ("newlayout","newtask"):
        rr=[r for r in rows if r["split"]==split];index={v["id"]:i for i,v in enumerate(rr)}
        g=[r for r in metrics if r["split"]==split and r["opposite"]];s0=np.array([index[r["ref"]] for r in g]);s1=np.array([index[r["id"]] for r in g]);tasks=np.array([r["task"] for r in g]);taskmap={r["id"]:r["held_by_decision"] for r in inventory["episodes"]}
        sign=np.array([int(taskmap[r["ref"]])-int(taskmap[r["id"]]) for r in g]);p3=np.array([r["peak_relative_xyz_mm"] for r in g]);hidden=np.array([r["mode"] in ("slick","slip") for r in g])
        effects[split]={}
        for m in ("prefix_all","prefix_state","prefix_vision","causal_all","last_all"):
            preds=[]
            for seed in (11,22,33):
                with np.load(R/"scores"/split/(m+"_s"+str(seed))/"scores.npz") as f:preds.append(f["decision"])
            s=np.mean(preds,0);delta=(s[s0]-s[s1])*sign;win=np.where(np.abs(delta)<1e-6,.5,(delta>0).astype(float));half=np.full_like(win,.5)
            effects[split][m]={}
            for k in thresholds:
                for allk,avail in (("all",np.ones(len(g),bool)),("hidden",hidden)):
                    mask=avail&(p3<=k)
                    effects[split][m][allk+"_max_"+str(k)+"mm"]=diff(win[mask],half[mask],tasks[mask])
    savejson(R/"realized_motion.json",dict(physical=summ,small_motion=effects,all_pairs=metrics))
if __name__=="__main__":main()
