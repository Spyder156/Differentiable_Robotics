"""Physically select two valid signed directions on disjoint source calibration states."""
import json,sys
from pathlib import Path
import numpy as np
from physics import apply,compare
sys.path.insert(0,"/tmp/continuity_reference/code")
from capture import open_env
R=Path("/tmp/continuity_shift")
def main():
    p=json.loads((R/"protocol.json").read_text());axes={"x":[1,0],"y":[0,1],"x+y":[1,1],"x-y":[1,-1]}
    cases={};records={}
    for c in p["cases"]:
        tag=c["suite"]+"_"+str(c["task"]);cc=dict(suite=c["suite"],task=c["task"])
        def physical(i,vec):
            e,o=open_env(dict(cc,init=i))
            try:return apply(e,c["target"],vec)[1]
            finally:e.close()
        bases={i:physical(i,[0,0]) for i in p["source_only_inits"]}
        trials=[];selected=None
        for size in p["sizes_mm"]:
            for axis in p["source_axis_candidates"]:
                v=np.array(axes[axis],dtype=float);v*=size/1000/np.linalg.norm(v);vv={}
                for i,baseline in bases.items():
                    for sign in (1,-1):
                        key=str(i)+"/"+str(sign);vv[key]=compare(baseline,physical(i,v*sign),c["target"],v*sign)
                passed=all(q["feasible"] for q in vv.values());trials.append(dict(size=size,axis=axis,checks=vv,passed=passed))
                if passed:selected=dict(axis=axis,size_mm=size,direction=v.tolist());break
            if selected:break
        cases[tag]=selected;records[tag]=trials;print(tag,selected,len(trials),flush=True)
    (R/"calibration.json").write_text(json.dumps(dict(cases=cases,records=records),indent=2)+"\n")
if __name__=="__main__":main()
