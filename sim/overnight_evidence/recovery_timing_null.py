"""Exact distribution under matched allocations of early, decision and unused retries."""
import collections
import itertools
import json

import numpy as np
from score_recovery import S


def exact(rows,choices,paths,strata_fields):
    groups=collections.defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in strata_fields)].append(r)
    pmf=np.ones(1);offset=0;actual=0;task_totals=collections.defaultdict(lambda:[0.,0]);calls=collections.Counter()
    for key,rs in sorted(groups.items()):
        chosen=tuple(choices[r["id"]] for r in rs);calls.update(chosen)
        worth=lambda plans:sum(paths[r["id"]][a]["goal"] for r,a in zip(rs,plans))
        costs=np.array([worth(v) for v in set(itertools.permutations(chosen))]);obs=worth(chosen)
        lo=int(costs.min());prob=np.bincount(costs-lo)/len(costs);pmf=np.convolve(pmf,prob)
        offset+=lo;actual+=obs
        task_totals[rs[0]["task_name"]][0]+=obs-costs.mean();task_totals[rs[0]["task_name"]][1]+=len(rs)
    axis=np.arange(len(pmf))+offset;assert np.isclose(pmf.sum(),1)
    v=np.array(list(task_totals.values()));pick=np.random.default_rng(986).integers(len(v),size=(10000,len(v)))
    ci=np.quantile(v[:,0][pick].sum(1)/v[:,1][pick].sum(1),[.025,.975])
    return dict(rows=len(rows),cells=len(groups),calls=dict(calls),actual=actual,expected=float(axis@pmf),tail=float(pmf[axis>=actual].sum()),
                task_interval95_points=(100*ci).tolist(),null_percentiles=np.interp([.025,.5,.975],np.cumsum(pmf),axis).tolist())


def main():
    rec=json.loads((S/"outcomes.json").read_text())["cases"];yp=json.loads((S/"decision_lock.json").read_text())["choices"]
    rows=[json.loads(x) for x in (S/"manifest.jsonl").read_text().splitlines()];rows=[r for r in rows if r["split"]=="test"]
    methods=["prefix_all_sequential_b50","prefix_state_sequential_b50","causal_all_sequential_b50","prefix_all_decision_b50","last_all_decision_b50"]
    out={}
    for method in methods:
        out[method]={}
        for population,rs in (("all",rows),("familiar",[r for r in rows if not r["heldout"]]),("unseen",[r for r in rows if r["heldout"]])):
            out[method][population]={k:exact(rs,yp[method],rec,fields) for k,fields in (("within_native_start",["group"]),("within_condition",["task_name","mode"]))}
    p=S/"timing_null.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(out,indent=1)+"\n");tmp.replace(p)
    print(out["prefix_all_sequential_b50"]["all"],flush=True)

if __name__=="__main__":main()
