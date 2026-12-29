"""Resume unmodified ACT on the measured scene and controller history left by a learned retry."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from driver import ROOT,HORIZON,Camera,Controller,emit,fields,h,photo,read_actor
from live import vector
from stream import finish,save

def execute(row,delay,bank,actor,cam):
    rid=row["id"]
    tape={k:bank[rid+"__"+k] for k in ("a","q","initial","fork","front_hash","physics","launch")}
    obs=yield("reset",dict(cmd="reset",row=row))
    assert str(tape["initial"])==obs["initial"]
    target=obs["target"];instruction=obs["instruction"]
    ctrl=Controller(actor,cam.language[cam.ids[cam.clean(obs["instruction"])]])
    fork=int(tape["fork"]);exit_at=fork+delay if fork>=0 else -1
    if exit_at>=0:assert exit_at%10==0
    exists=0<=exit_at<len(tape["a"])
    reached=False;previous=np.zeros(7,"f");plan=None;launched=-1;texture_diffs=0
    trace=fields("a q frames rgb wrist grasp rise launch pre_exit")
    for t in range(HORIZON[row["meta"]["suite"]]+1):
        im,wr,q=obs["img"],obs["wrist"],obs["q"];end=obs["done"] or t==HORIZON[row["meta"]["suite"]]
        if not reached:
            assert t<len(tape["physics"]) and str(tape["physics"][t])==obs["physics"],(rid,t,"physics")
            texture_diffs+=int(str(tape["front_hash"][t])!=h(im))
            if t<len(tape["q"]):assert np.array_equal(q,tape["q"][t]),(rid,t,"q")
        trace["q"].append(q);trace["grasp"].append(obs["grasp"][target]);trace["rise"].append(obs["rise"][target])
        if t%8==0 or end:
            trace["frames"].append(t);trace["rgb"].append(photo(im));trace["wrist"].append(photo(wr))
        if end:break
        if exists and t>=exit_at-actor.cfg.history+1:
            z=yield("encode",im);ctrl.hist.append((z.copy(),q.copy(),previous.copy(),t))
        if exists and t>=exit_at:
            reached=True
            if t%10==0:
                plan=emit(actor,ctrl);launched=t;trace["launch"].append(t)
            u=plan[t-launched].copy()
        else:
            u=tape["a"][t].copy()
            if t in tape["launch"]:trace["launch"].append(t)
        trace["pre_exit"].append(not reached);trace["a"].append(u)
        obs=yield("step",dict(cmd="step",a=u.tolist()));previous=obs["applied"];assert np.array_equal(previous,u)
    assert reached==exists
    save(f'handoff/{row["split"]}/exit_{delay}/{rid}.npz',dict(**{k:np.asarray(v) for k,v in trace.items()},id=rid,
        initial=str(tape["initial"]),success=bool(obs["done"]),steps=t,entry=fork,release=exit_at if reached else -1,
        front_prefix_differences=texture_diffs,instruction=instruction))

def main(split,width):
    spec=json.loads((ROOT/"handoff_protocol.json").read_text())
    cam=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=cam
    actor=read_actor(ROOT/"bidi_11.pt")
    rows=[r for r in spec["rows"] if r["split"]==split]
    with np.load(ROOT/("handoff_"+split+".npz")) as bank:
        def case(row):
            for delay in spec["exit_delays"]:yield from execute(row,delay,bank,actor,cam)
        vector(rows,width,case)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--width",type=int,default=2);a=p.parse_args()
    try:main(a.split,a.width)
    finally:finish()
