"""Compare a clock with reassigning its already selected times on the same 18 native trees."""
from pathlib import Path
import json

import numpy as np

from fit_workflow import FIT,json_file,digest


DESIGN={"assignment":"After source fits and before opening the new test outcomes, add a randomized timing diagnostic. For each learned ensemble freeze the 18 choices, preserving their exact multiset of requested times. Compute the exact expectation under uniformly permuting them both globally and within instruction, where the two rows are nominal/far. Every recipient is scored using its own realized native outcome at the assigned tick, falling back to carry if that tick was unavailable. Report expected and actual elective calls and task-cluster paired intervals. No tuning, model selection or new deployment."}


def declare():
    FIT.mkdir(exist_ok=True,parents=True)
    p=FIT/"allocation_protocol.json"
    if p.exists():assert json.loads(p.read_text())==DESIGN
    else:
        assert not (FIT/"decision_lock.json").exists() and not (FIT/"scores.json").exists()
        json_file(p,DESIGN)


def compute():
    cases=json.loads((FIT/"scores.json").read_text())["cases"];out={}
    p=FIT/"allocation_protocol.json";assert json.loads(p.read_text())==DESIGN
    for method in ("signed","direct"):
        for within in (True,False):
            cells=[]
            for c in cases:
                donors=[d for d in cases if not within or d["task"]==c["task"]]
                choices=[d["selected"][method]["choice"]for d in donors]
                own=c["selected"][method]
                successes=[c["selected"][choice]["success"]for choice in choices]
                calls=[c["selected"][choice]["elective"]for choice in choices]
                cells.append(dict(task=c["task"],observed=own["success"],actual_calls=own["elective"],
                                expected=float(np.mean(successes)),expected_calls=float(np.mean(calls))))
            tasks=sorted({c["task"]for c in cells})
            ds=np.array([np.mean([c["observed"]-c["expected"]for c in cells if c["task"]==t])for t in tasks])
            draws=np.random.default_rng(5187).integers(len(tasks),size=(20000,len(tasks)))
            out[method+("_within_instruction"if within else "_global")]=dict(completed=sum(c["observed"]for c in cells),
                 expected=sum(c["expected"]for c in cells),actual_calls=sum(c["actual_calls"]for c in cells),
                 expected_calls=sum(c["expected_calls"]for c in cells),n=len(cells),tasks=len(tasks),
                 success_rate_delta=float(ds.mean()),paired_task_ci95=np.quantile(ds[draws].mean(1),[.025,.975]).tolist())
    # Secondary descriptive audit added after opening the sealed panel.
    by_task={}
    for task in sorted({r["task"]for r in cases}):
        cells=[r for r in cases if r["task"]==task]
        branches=list(cells[0]["payoffs"])
        by_task[task]=dict(shared_time_oracle=max(sum(c["payoffs"][b]for c in cells)for b in branches),
          independent_time_oracle=sum(max(c["payoffs"].values())for c in cells),
          changed_by_condition={m:len({c["selected"][m]["choice"]for c in cells})>1 for m in ("signed","direct")})
    json_file(FIT/"allocation.json",dict(protocol=digest(p),scores=digest(FIT/"scores.json"),statistics=out,
                      posthoc_shared_time_headroom=by_task))


if __name__=="__main__":
    import sys
    (declare if sys.argv[1]=="register" else compute)()
