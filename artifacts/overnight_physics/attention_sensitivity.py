"""Check whether the matched mature-history comparison depends on one task or fit."""
import json
from pathlib import Path
import sys

import numpy as np


def run(root):
    base=root/"token_maturity"
    assert json.loads((base/"verified.json").read_text())["independent_hdd_rescore"]
    records=json.loads((base/"outcomes.json").read_text())
    tasks=sorted({(r["suite"],r["task"]) for r in records})
    seeds=sorted({r["seed"] for r in records})
    cells=np.empty((len(tasks),len(seeds)))
    for i,task in enumerate(tasks):
        for j,seed in enumerate(seeds):
            v=[r for r in records if (r["suite"],r["task"])==task and r["seed"]==seed]
            assert len(v)==2 and len({r["init"] for r in v})==2
            cells[i,j]=np.mean([r["full"]["goal"]-r["mature_prefix"]["goal"] for r in v])
    rng=np.random.default_rng(292312)
    a=rng.integers(len(tasks),size=(30000,len(tasks)))
    b=rng.integers(len(seeds),size=(30000,len(seeds)))
    diff=cells[a[:,:,None],b[:,None,:]].mean(axis=(1,2))
    positive=sum(cells.mean(1)>0);tie=sum(cells.mean(1)==0)
    out=dict(seeded_executions=len(records),tasks=len(tasks),seeds=seeds,
        paired_result_per_seed={s:{k:sum(r[m]["goal"] for r in records if r["seed"]==s) for k,m in (("revise","full"),("mask_later","mature_prefix"))} for s in seeds},
        tasks_favor_revision=int(positive),tasks_tied=int(tie),tasks_favor_mask=int(len(tasks)-positive-tie),
        task_and_fit_crossed_interval_pp=(100*np.quantile(diff,[.025,.975])).tolist(),
        leave_one_task_out_range_pp=[float(100*fn([np.delete(cells,i,axis=0).mean() for i in range(len(tasks))])) for fn in (min,max)],
        scope="Sensitivity resamples task identities and fit seeds independently, preserving both paired layouts in a cell. Three fits limit estimation of training-run variation. These are the same native trials.")
    (base/"seed_sensitivity.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":run(Path(sys.argv[1]))

