"""Score implementable clocks and their oracle ceiling from paired native task outcomes."""
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from transfer_design import atomic,sha


def summarize(root,verify=False):
    d=json.loads((root/"protocol.json").read_text())
    rows=json.loads((root/"matched_pairs.json").read_text())
    assert len(rows)==len(d["cases"])==240
    e=np.array([r["early"] for r in rows])
    l=np.array([r["late"] for r in rows])
    tasks=np.array([r["task_index"] for r in rows])
    if verify:
        for r in rows:
            for k in ("early","late"):
                with np.load(root/"native"/k/r["id"]) as f:
                    assert int(f["success"])==r[k] and str(f["checkpoint"])==d["motor"]
    prob={}
    for rule in ("direct","turn"):
        for mode in ("base","outcome_fit"):
            arr=np.full((3,len(rows)),np.nan)
            for s,seed in enumerate((11,22,33)):
                for fold in (0,1):
                    p=root/"models"/f"{rule}_{fold}_{seed}.json"
                    z=json.loads(p.read_text())
                    assert sha(p.with_suffix(".pt"))==z["weight"]
                    ii=z["eval_indices"]
                    assert not (set(tasks[ii])&set(z["source_ids"]))
                    arr[s,ii]=z[mode]
            assert np.isfinite(arr).all()
            prob[rule+"/"+mode]=arr
    prob.update(early=np.ones((3,len(rows))),late=np.zeros((3,len(rows))),oracle=np.tile(e>l,(3,1)).astype(float))
    values={k:l[None,:]+v*(e-l)[None,:] for k,v in prob.items()}
    def contrast(k,j):
        a=(values[k]-values[j]).mean(0)
        per=np.array([a[tasks==t].mean() for t in np.unique(tasks)])
        boot=np.random.default_rng(7063).choice(per,(10000,len(per))).mean(1)
        return dict(task_delta=float(per.mean()),paired_interval=np.quantile(boot,[.025,.975]).tolist(),per_task=per.tolist())
    effects={k+" vs "+j:contrast(k,j) for k,j in (("turn/outcome_fit","direct/outcome_fit"),("turn/outcome_fit","turn/base"),("direct/outcome_fit","direct/base"),("turn/outcome_fit","late"),("turn/outcome_fit","early"),("oracle","late"))}
    score=dict(rollouts=480,counterfactual_pairs=240,tasks=len(set(tasks)),frozen_motor_seeds=1,fit_seeds=3,reached=sum(r["reached"] for r in rows),
               early_wins=int((e>l).sum()),late_wins=int((l>e).sum()),ties=int((l==e).sum()),both_solve=int(((l==1)&(e==1)).sum()),
               rates={k:dict(expected_native_solves=float(v.sum(1).mean()),deterministic_solves_per_seed=(l[None,:]+(prob[k]>.5)*(e-l)[None,:]).sum(1).tolist()) for k,v in values.items()},
               contrasts=effects,by_task={str(int(t)):dict(n=int((tasks==t).sum()),early=int(e[tasks==t].sum()),late=int(l[tasks==t].sum()),early_wins=int(((e>l)&(tasks==t)).sum()),late_wins=int(((l>e)&(tasks==t)).sum())) for t in np.unique(tasks)})
    if verify:
        assert score==json.loads((root/"cut_scores.json").read_text())
        count=len((root/"producer.sha256").read_text().splitlines())
        assert count>520
        atomic(root/"verified.json",dict(physical_outcomes=480,matched_pairs=240,producer_digests=count,terminal_rescore=True))
    else:
        atomic(root/"cut_scores.json",score)
        (root/"scored.complete").write_text("240 paired single interventions verified.\n")


if __name__=="__main__":
    summarize(Path(sys.argv[1]),"--verify" in sys.argv)
