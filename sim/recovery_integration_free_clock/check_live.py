"""Compare fully deployed decisions to their independently sealed branch predictions."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_text())

def main(root):
    base=root/"phase_grid"
    gate=read(base/"fit/weights_lock.json")["weights_sha256"]
    decisions=read(base/"fit/test_decisions.json")["rows"]
    assert len(decisions)==18
    if isinstance(decisions,dict):
        decisions=[dict(id=i,**r) for i,r in decisions.items()]
    rows=[]
    for r in decisions:
        rid=r["id"]
        for name in ("signed","direct"):
            choice=r["methods"][name]["choice"]
            with np.load(base/"live/test"/name/(rid+".npz")) as actual, np.load(base/"test"/choice/(rid+".npz")) as measured:
                assert str(actual["gate_sha256"])==gate
                af=int(actual["fork"]);mf=int(measured["fork"])
                n=min(len(actual["a"]),len(measured["a"]))
                difference=np.flatnonzero(np.any(actual["a"][:n]!=measured["a"][:n],axis=1))
                errors=np.abs(actual["a"][:n]-measured["a"][:n])
                common=min(t for t in (af if af>=0 else n,mf if mf>=0 else n,n))
                rows.append(dict(id=rid,method=name,choice=choice,actual_tick=af,chosen_tick=mf,
                    goal=int(actual["success"]),estimated=int(measured["success"]),initial_equal=str(actual["initial"])==str(measured["initial"]),
                    decision_equal=af==mf,first_command_difference=int(difference[0]) if len(difference) else None,
                    predecision_action_max=float(errors[:common].max()) if common else 0.,
                    decisions=json.loads(str(actual["opportunities"]))))
    summary={}
    for name in ("signed","direct"):
        group=[r for r in rows if r["method"]==name]
        summary[name]=dict(n=len(group),live_goals=sum(r["goal"] for r in group),sealed_goals=sum(r["estimated"] for r in group),
           same_decisions=sum(r["decision_equal"] for r in group),same_outcomes=sum(r["goal"]==r["estimated"] for r in group),
           same_initial=sum(r["initial_equal"] for r in group),largest_prefix_command_difference=max(r["predecision_action_max"] for r in group))
    out=base/"live_summary.json";out.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n")
    print(summary)

if __name__=="__main__":main(Path(sys.argv[1]))
