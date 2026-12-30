"""Deploy genuine 600-update and masked-advantage observers on common released actions."""
import json
from pathlib import Path

import numpy as np
import torch

from common import Motor,write_array
import deploy

ROOT=Path("/workspace/fair_binary")


def verify(protocol):
    result={}
    for panel in ("final","stress"):
        for mode in ("direct","turn"):
            r=dict(n=0,goals=[0,0],steps=[0,0],calls=[0,0],only_true=0,only_masked=0,
                   same_pre_action=0,same_pre_inputs=0,all_starts_equal=0)
            for case in protocol[panel]["cases"]:
                runs=[]
                for i,family in enumerate(("true","masked")):
                    path=ROOT/family/"target"/(case["id"]+"_"+mode+".npz")
                    with np.load(path) as z:
                        a,s,proposals=z["a"],z["starts"],z["plans"]
                        ix=np.searchsorted(s,np.arange(len(a)),side="right")-1;age=np.arange(len(a))-s[ix]
                        assert np.array_equal(a,proposals[ix,age])
                        threshold=json.loads((ROOT/family/"thresholds.json").read_text())[mode]["threshold"]
                        before=np.r_[0,age[:-1]+1];eligible=(before>=3)&(before<10)
                        assert np.array_equal(s,np.flatnonzero((np.arange(len(a))==0)|(before==10)|(eligible&(z["scores"]>threshold))))
                        goal=int(z["success"]);r["goals"][i]+=goal;r["steps"][i]+=len(a);r["calls"][i]+=len(s)
                        runs.append((goal,s,a,z["signatures"],tuple(z["initial"])))
                (g,s,a,o,init),(b,t,v,p,other)=runs;n=min(len(a),len(v))
                first=min([n]+[j for j in set(s)^set(t) if j<n]);r["n"]+=1
                r["all_starts_equal"]+=int(init==other);r["only_true"]+=int(g>b);r["only_masked"]+=int(b>g)
                r["same_pre_action"]+=int(np.array_equal(a[:first],v[:first]));r["same_pre_inputs"]+=int(np.array_equal(o[:first+1],p[:first+1]))
            result[panel+"/"+mode]=r
    (ROOT/"paired.json").write_text(json.dumps(result,indent=2)+"\n")


def main():
    torch.set_num_threads(1);motor=Motor()
    protocol=json.loads((deploy.PRIMARY/"protocol.json").read_text())
    for family in ("true","masked","zero"):
        deploy.ROOT=ROOT/family;models=deploy.observers()
        p=deploy.ROOT/"thresholds.json"
        thresholds=json.loads(p.read_text()) if p.exists() else deploy.calibrate(motor,models)
        out=deploy.ROOT/"target";out.mkdir(exist_ok=True)
        for split in ("final","stress"):
            if split=="stress" and family=="zero":continue
            env=deploy.new_env(split=="stress",29512)
            try:
                for case in protocol[split]["cases"]:
                    if family=="zero" and case["task"] not in (0,4):continue
                    for mode in ("direct","turn"):
                        target=out/(case["id"]+"_"+mode+".npz")
                        if target.exists():continue
                        result=deploy.run_case(env,motor,models,case,mode,thresholds,None)
                        write_array(target,**result,family=family,donor_sha="")
                        print(family,target.name,flush=True)
            finally:env.close()
    verify(protocol)
    assert sum(1 for _ in ROOT.glob("*/target/*.npz"))==448


if __name__=="__main__":main()

