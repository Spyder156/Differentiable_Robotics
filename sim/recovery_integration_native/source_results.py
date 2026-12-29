"""Summarize the sealed source-teaching corpus, retaining all unsuccessful attempts."""
import argparse
import json
from pathlib import Path
import numpy as np
from design import ARMS
def analyze(root):
    spec=json.loads((root/"protocol.json").read_text());cases=[r for r in spec["rows"]if r["split"]=="source"]
    outcomes=[]
    for r in cases:
        row=dict(id=r["id"],mode=r["mode"],task=r["task_name"],layout=r["init"],suite=r["meta"]["suite"],arms={})
        for arm in ARMS:
            with np.load(root/"source/branches"/(r["id"]+"_"+arm+".npz"))as d:
                ix=int(d["truth_target"]);grasp=d["truth_grasp"][:,ix]
                row["arms"][arm]=dict(goal=int(d["success"]),touch=int(d["truth_touch"][:,ix].any()),
                    grasp=int(grasp.any()),lift25=int((grasp&(d["truth_rise"][:,ix]>.025)).any()),length=int(d["steps"]))
                if arm=="carry":row["early"]=int(d["early"]);row["late"]=int(d["late"]);row["trigger"]=str(d["trigger"])
        outcomes.append(row)
    counts={}
    for arm in ARMS:
        counts[arm]={k:sum(r["arms"][arm][k]for r in outcomes)for k in ("goal","touch","grasp","lift25")}
    variation={}
    for label,options in (("same_decoder",("carry","early_refresh","late_refresh")),("supplied_recovery",("carry","early_retry","late_retry"))):
        y=np.array([[r["arms"][k]["goal"]for k in options]for r in outcomes])
        variation[label]=dict(oracle=int(y.max(1).sum()),changes=int(np.count_nonzero(y.max(1)!=y.min(1))),early_only=int(((y[:,1]==1)&(y[:,0]==0)&(y[:,2]==0)).sum()),late_only=int(((y[:,2]==1)&(y[:,1]==0)&(y[:,0]==0)).sum()))
    return dict(n=len(cases),counts=counts,variation=variation,rows=outcomes)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();d=analyze(a.root);(a.root/"source_results.json").write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps({k:v for k,v in d.items()if k!="rows"},indent=2))
