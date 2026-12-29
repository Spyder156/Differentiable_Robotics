"""Score matched recovery-teaching breadth on genuinely new starts and all task groups."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"recovery_integration_eval"))
from common import paired
from source import read,sha

METHODS=("carry","late_original","late_supported","late_expanded")

def score(root, folder=None):
    folder = root / "coverage" if folder is None else folder
    spec=read(folder/"protocol.json");weights=read(folder/"weights_lock.json")
    records=[];prefix_differences={k:0 for k in ("q","a","front","wrist","physics")}
    for r in spec["target"]:
        rid=r["id"];arms={};common=None
        for method in METHODS:
            p=folder/"test"/method/(rid+".npz")
            with np.load(p) as z:
                commands=z["a"];hand=z["q"];initial=str(z["initial"]);fork=int(z["fork"]);idx=int(z["truth_target"])
                grasp=z["truth_grasp"][:,idx];lift=z["truth_rise"][:,idx]>=.025
                if method=="carry":common=(commands.copy(),hand.copy(),initial,int(z["late"]))
                else:
                    n=fork if fork>=0 else len(commands)
                    assert str(z["actor_sha256"])==weights[method] and initial==common[2] and fork==common[3]
                    assert np.array_equal(commands[:n],common[0][:n]) and np.array_equal(hand[:n],common[1][:n])
                    for name,val in json.loads(str(z["prefix_error"])).items():prefix_differences[name]+=val
                arms[method]=dict(goal=int(z["success"]),lift=int((grasp&lift).any()),plans=len(z["launch"]),steps=len(commands))
        task=r["task_name"];group="previously_supervised" if task in spec["supported"] else "newly_supervised" if task in spec["additional"] else "withheld"
        records.append(dict(id=rid,task=task,group=group,mode=r["mode"],layout=r["init"],arms=arms))
    panels={}
    for key in ("all","previously_supervised","newly_supervised","withheld","nominal","offset_far","slip"):
        group=[r for r in records if key=="all" or key in (r["group"],r["mode"])]
        subset={k:{m:sum(r["arms"][m][k] for r in group) for m in METHODS} for k in ("goal","lift","plans")}
        comparisons={}
        for first,second in (("late_expanded","late_original"),("late_expanded","late_supported"),("late_supported","late_original"),("late_expanded","carry")):
            comparisons[first+"_vs_"+second]=paired([r["arms"][first]["goal"] for r in group],[r["arms"][second]["goal"] for r in group],[r["task"] for r in group])
        panels[key]=dict(n=len(group),**subset,comparisons=comparisons)
    params={g:read(folder/g/"weights_lock.json") for g in ("supported","expanded")}
    out=dict(panels=panels,rows=records,training=params,prefix_differences=prefix_differences,registry=sha(folder/"protocol.json"))
    (folder/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:p["goal"] for k,p in panels.items()})
if __name__=="__main__":score(Path(sys.argv[1]))
