"""Check whether each delayed disturbance is observationally distinguishable at either stage."""
from pathlib import Path
import sys

import numpy as np

from score import read,save,sha


def main(base):
    p=base/"sensor_readout/timing_union";scores=read(p/"decisions.json")
    by_id={r["id"]:r for r in scores["rows"]}
    report={}
    for split,n_original in (("source",36),("new",54)):
        with np.load(p/(split+".npz"))as pack:
            ids=pack["ids"].tolist();arrays={k:pack[k]for k in ("exterior","wrist","fingers","language")}
        cases=[]
        for i,key in enumerate(ids[n_original:],n_original):
            nominal=key.rsplit("_",1)[0]+"_nominal";j=ids.index(nominal)
            stages={}
            for window,t in (("early",0),("late",1)):
                changes={k:float(np.max(np.abs(x[i,t].astype("f")-x[j,t].astype("f"))))for k,x in arrays.items()}
                same=all(v==0 for v in changes.values())
                detail=dict(inputs_equal=same,max_change=changes)
                if split=="new":
                    differences={m:float(by_id[key][window+"_utilities"][m]-by_id[nominal][window+"_utilities"][m])for m in scores["models"]}
                    if same:assert max(abs(v)for v in differences.values())<=2e-6
                    detail["mean_score_change"]=differences
                stages[window]=detail
            cases.append(dict(id=key,nominal=nominal,**stages))
        report[split]=dict(cases=len(cases),identical_observation_early=sum(c["early"]["inputs_equal"]for c in cases),
                 identical_observation_late=sum(c["late"]["inputs_equal"]for c in cases),rows=cases)
    save(p/"temporal_observability.json",dict(decisions=sha(p/"decisions.json"),exposure=report,
         description="Exact equality on the complete deployed twenty-frame observation tensors and goal. The audit does not consume or rate physical outcomes."))


if __name__=="__main__":main(Path(sys.argv[1]))
