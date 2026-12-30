"""Prospective transfer of task-specific clocks to two new LIBERO layouts and a fresh action noise draw."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from common import ROOT as TEACHER, Motor,sha,write_array
from deploy import new_env,observers,run_case

ROOT=Path("/workspace/fair_calendar")
TAGS=("fixed8","fixed10","live_turn","live_direct","tape_turn","rotated_turn","tape_direct")


def preregister():
    roster=json.loads(Path("/workspace/fair_reference/protocol.json").read_text())["final"]["cases"]
    cases=[];sources={};thresholds=json.loads((TEACHER/"thresholds.json").read_text())
    for prior in roster:
        layout={18:15,34:42}[prior["init"]]
        c=dict(prior,init=layout,draw=33,id=prior["id"].replace(f"_i{prior['init']:02d}",f"_i{layout:02d}"))
        c.pop("donor",None);cases.append(c)
        for mode in ("turn","direct"):
            source=TEACHER/"target"/(prior["id"]+"_"+mode+".npz")
            with np.load(source) as z:
                gaps=np.diff(z["starts"]).astype(int)
                assert len(gaps)>0 and min(gaps)>=3 and max(gaps)<=10
                seed=int.from_bytes(hashlib.sha256(("calendar/"+c["id"]).encode()).digest()[:8],"little")
                offset=1+seed%(len(gaps)-1) if len(gaps)>1 else 0
                sources[c["id"]+"/"+mode]=dict(path=source.name,sha=sha(source),gaps=gaps.tolist(),offset=offset,
                                              last_launch=int(z["starts"][-1]),steps=int(z["steps"]))
    assert len({c["id"] for c in cases})==80 and len(sources)==160
    lock=dict(cases=cases,sources=sources,thresholds=sha(TEACHER/"thresholds.json"),
              models={m:sha(TEACHER/(m+".pt")) for m in ("turn","direct")},
              protocol=sha(ROOT/"calendar_confirmation.json"),source_sha={x:sha(ROOT/x) for x in ("deploy.py","clock_transfer.py")})
    for mode in lock["models"]:assert lock["models"][mode]==thresholds[mode]["model_sha"]
    p=ROOT/"registration.json"
    if p.exists():assert json.loads(p.read_text())==lock
    else:p.write_text(json.dumps(lock,indent=2)+"\n")
    return lock


def execute():
    lock=preregister();motor=Motor();nets=observers();torch.set_num_threads(1)
    limit=json.loads((TEACHER/"thresholds.json").read_text())
    env=new_env(False,29391);dest=ROOT/"target";dest.mkdir(exist_ok=True)
    try:
        for c in lock["cases"]:
            for tag in TAGS:
                path=dest/(c["id"]+"_"+tag+".npz")
                if path.exists():continue
                source=None;gaps=None
                if tag=="fixed8":mode="fixed"
                elif tag=="fixed10":mode="donor";gaps=[10]
                elif tag.startswith("live_"):mode=tag.split("_")[1]
                else:
                    mode="donor";source=lock["sources"][c["id"]+"/"+tag.split("_")[1]];gaps=source["gaps"]
                    if tag=="rotated_turn":gaps=np.roll(gaps,-source["offset"]).tolist()
                result=run_case(env,motor,nets,c,mode,limit,gaps)
                write_array(path,**result,treatment=tag,tape_sha=source["sha"] if source else "")
                print(path.name,flush=True)
    finally:env.close()


def audit():
    lock=json.loads((ROOT/"registration.json").read_text())
    rows=[];start_ok=0
    for c in lock["cases"]:
        runs={}
        for tag in TAGS:
            with np.load(ROOT/"target"/(c["id"]+"_"+tag+".npz")) as z:
                n=int(z["steps"]);cuts=z["starts"];owner=np.searchsorted(cuts,np.arange(n),side="right")-1
                ages=np.arange(n)-cuts[owner]
                assert cuts[0]==0 and ages.max()<10 and np.array_equal(z["a"],z["plans"][owner,ages])
                times=np.arange(n);prev_age=np.r_[0,ages[:-1]+1];max_support=None
                if tag.startswith("fixed"):
                    assert np.array_equal(cuts,np.arange(0,n,int(tag[5:])))
                elif tag.startswith("live"):
                    mode=tag.split("_")[1];thr=json.loads((TEACHER/"thresholds.json").read_text())[mode]["threshold"]
                    assert np.array_equal(cuts,np.flatnonzero((times==0)|(prev_age==10)|((prev_age>=3)&(z["scores"]>thr))))
                else:
                    src=lock["sources"][c["id"]+"/"+tag.split("_")[1]]
                    assert str(z["tape_sha"])==src["sha"]
                    gaps=np.array(src["gaps"])
                    if tag=="rotated_turn":gaps=np.roll(gaps,-src["offset"])
                    assert np.array_equal(np.diff(cuts),np.resize(gaps,len(cuts)-1))
                    max_support=int(gaps.sum())
                runs[tag]=dict(goal=int(z["success"]),steps=n,calls=len(cuts),initial=z["initial"].tolist(),
                               supported_ticks=min(n,max_support) if max_support is not None else n,
                               stored=(cuts,z["a"],z["signatures"]))
        source=runs["tape_turn"]
        for name,other in runs.items():
            a,ca,sa=source["stored"];b,cb,sb=other["stored"]
            t=np.arange(min(len(ca),len(cb)))
            diff=np.flatnonzero(np.isin(t,a)!=np.isin(t,b));k=int(diff[0]) if len(diff) else len(t)
            other["exact_start_relative_to_tape"]=other["initial"]==source["initial"]
            other["command_prefix_relative_to_tape"]=bool(np.array_equal(ca[:k],cb[:k]))
            other["observation_prefix_relative_to_tape"]=bool(np.array_equal(sa[:k+1],sb[:k+1]))
        start_ok+=all(v["exact_start_relative_to_tape"] for v in runs.values())
        for v in runs.values():v.pop("stored")
        rows.append(dict(case=c,arms=runs))
    (ROOT/"audit.json").write_text(json.dumps(dict(complete=len(rows),all_arms_same_start=start_ok,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    {"lock":preregister,"execute":execute,"audit":audit}[sys.argv[1]]()

