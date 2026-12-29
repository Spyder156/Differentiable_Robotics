"""Re-query the frozen ACT on its old observed history to separate phase restart from seeing a change."""
import argparse
import json
import os
from collections import deque
from pathlib import Path
import numpy as np

def bank(root,output):
    control=json.loads((root/"controls_protocol.json").read_text());values={}
    for ident in control["stale_cases"]:
        with np.load(root/"test/observations"/f"{ident}.npz")as f:
            for k in ("a","q","launch","proposal","early","late","initial"):
                values[f"{ident}__{k}"]=f[k]
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,**values)

def run_trial(row,actor,cam,stage,stored,sha):
    from driver import HORIZON,Controller,emit,fields,h,photo
    from stream import save
    obs=yield ("reset",dict(cmd="reset",row=row))
    lang=obs["instruction"];idx=cam.ids[cam.clean(lang)];ctrl=Controller(actor,cam.language[idx])
    original=obs["initial"];names=obs["names"];target=obs["target"]
    ident=row["id"];old={k:stored[f"{ident}__{k}"] for k in ("a","q","launch","proposal","early","late","initial")}
    fork=int(old[stage]);prev=np.zeros(7,np.float32);held=None;held_start=None;phase_history=None
    pre_q_mismatch=0;emission_error=None
    trace=fields("z q prev a ticks launch proposal frames rgb wrist physics q_hash front_hash wrist_hash truth_touch truth_grasp truth_rise truth_clauses")
    for t in range(HORIZON[row["meta"]["suite"]]+1):
        im,w,q=obs["img"],obs["wrist"],obs["q"]
        for k,v in (("physics",obs["physics"]),("q_hash",h(q)),("front_hash",h(im)),("wrist_hash",h(w)),
                  ("truth_touch",obs["touch"]),("truth_grasp",obs["grasp"]),("truth_rise",obs["rise"]),("truth_clauses",obs["clauses"])):
            trace[k].append(v)
        terminal=bool(obs["done"]) or t==HORIZON[row["meta"]["suite"]]
        if t%8==0 or terminal:trace["frames"].append(t);trace["rgb"].append(photo(im));trace["wrist"].append(photo(w))
        if terminal:break
        z=yield ("encode",im)
        ctrl.hist.append((z.copy(),q.copy(),prev.copy(),t))
        if fork>=0 and t<=fork:pre_q_mismatch+=int(not np.array_equal(q,old["q"][t]))
        if t%10==0:
            held=emit(actor,ctrl);held_start=t
            if fork>=0 and t==fork-5:phase_history=deque(ctrl.hist,maxlen=actor.cfg.history)
            if t<fork:
                # Follow the same physically executed controls as the registered primary trajectory.
                index=list(old["launch"]).index(t);held=old["proposal"][index]
            trace["launch"].append(t);trace["proposal"].append(held.copy())
        elif t==fork:
            # One actual equal-cost ACT call on the same observed prefix available five ticks ago.
            latest=ctrl.hist;ctrl.hist=phase_history;reissued=emit(actor,ctrl);ctrl.hist=latest
            emission_error=float(np.max(abs(reissued-held)))
            # Old-plan restart is defined by the old committed commands even if a camera differs.
            trace["launch"].append(t);trace["proposal"].append(held.copy());held_start=t
        action=old["a"][t] if t<fork else held[t-held_start]
        for k,v in (("ticks",t),("z",z),("q",q),("prev",prev),("a",action)):trace[k].append(v)
        obs=yield ("step",dict(cmd="step",a=action.tolist()));prev=obs["applied"]
        assert np.array_equal(prev,action)
    trace={k:np.asarray(v)for k,v in trace.items()}
    trace.update(id=ident,arm=f"{stage}_stale",initial=original,initial_matches=bool(original==str(old["initial"])),
          actor_sha256=sha,success=bool(obs["done"]),steps=t,early=int(old["early"]),late=int(old["late"]),fork=fork,
          task_name=row["task_name"],instruction=lang,task_index=idx,truth_target=target,truth_objects=names,
          old_history_reissue_max_abs=np.nan if emission_error is None else emission_error,prefix_q_mismatch=pre_q_mismatch)
    save(f'test/stale/{ident}_{stage}_stale.npz',trace)

def run(args):
    from driver import ROOT,Camera,read_actor
    from live import model_sha,vector
    p=json.loads((ROOT/"protocol.json").read_text());c=json.loads((ROOT/"controls_protocol.json").read_text())
    assert model_sha(ROOT/"protocol.json")==c["protocol"]
    cam=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=cam
    weights=ROOT/"bidi_11.pt";actor=read_actor(weights);sha=model_sha(weights)
    with np.load(args.bank)as stored:
        for stage in ("early","late"):
            selected=[r for r in p["rows"]if r["id"] in c["stale_cases"]]
            vector(selected,args.width,lambda row:run_trial(row,actor,cam,stage,stored,sha))

if __name__=="__main__":
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    b=s.add_parser("bank");b.add_argument("root",type=Path);b.add_argument("output",type=Path)
    r=s.add_parser("run");r.add_argument("bank",type=Path);r.add_argument("--width",type=int,default=7)
    a=p.parse_args()
    if a.cmd=="bank":bank(a.root,a.output)
    else:
        from stream import finish
        try:run(a)
        finally:finish()
