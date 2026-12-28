"""Exact conditional allocation check on the already sealed native carry/retry branch endpoints."""
import collections
import itertools
import json

import numpy as np
from score_recovery import S


def evaluate(rows,choices,cases):
    strata=collections.defaultdict(list)
    for r in rows:strata[(r["task_name"],r["mode"])].append(r)
    observed=0;expected=0.;always=0;distribution=np.ones(1);start=0;contrib={};summary=[]
    for (t,m),rs in sorted(strata.items()):
        carry=np.array([cases[r["id"]]["carry"]["goal"] for r in rs])
        delta=np.array([cases[r["id"]]["decision"]["goal"] for r in rs])-carry
        picked=np.array([choices[r["id"]]=="decision" for r in rs])
        k=int(picked.sum())
        # All C(4,k) possible physical allocations have the same exact number of calls in this cell.
        gains=np.asarray([int(delta[list(js)].sum()) if js else 0 for js in itertools.combinations(range(len(rs)),k)],int)
        pmf=np.bincount(gains-gains.min()).astype(float);pmf/=len(gains);distribution=np.convolve(distribution,pmf)
        start+=int(gains.min());value=int(delta[picked].sum());avg=float(gains.mean())
        observed+=int(carry.sum())+value;expected+=int(carry.sum())+avg;always+=int(carry.sum())
        if t not in contrib:contrib[t]=[0.,0]
        contrib[t][0]+=value-avg;contrib[t][1]+=len(rs)
        summary.append(dict(task=t,condition=m,n=len(rs),retry_calls=k,actual_goals=int(carry.sum())+value,expected_goals=float(carry.sum())+avg))
    axis=np.arange(len(distribution))+start+always;assert np.isclose(distribution.sum(),1.)
    cv=np.array(list(contrib.values()));rs=np.random.default_rng(455).integers(len(cv),size=(10000,len(cv)))
    boot=cv[:,0][rs].sum(1)/cv[:,1][rs].sum(1)
    return dict(n=len(rows),strata=len(strata),goals=observed,exact_expected_goals_at_identical_cell_budgets=expected,
                advantage_points=(observed-expected)/len(rows)*100,task_cluster_delta_points95=(np.quantile(boot,[.025,.975])*100).tolist(),
                exact_null_tail_probability_ge_observed=float(distribution[axis>=observed].sum()),
                null_support=[int(axis[distribution>0].min()),int(axis[distribution>0].max())],cell_allocations=summary)


def main():
    rec=json.loads((S/"outcomes.json").read_text())["cases"];yp=json.loads((S/"decision_lock.json").read_text())["choices"]
    rows=[json.loads(x) for x in (S/"manifest.jsonl").read_text().splitlines()];rows=[r for r in rows if r["split"]=="test"]
    populations={"all":rows,"exclude_severe_pulse":[r for r in rows if r["mode"]!="slip"],
        "heldout_instruction":[r for r in rows if r["heldout"]],"familiar":[r for r in rows if not r["heldout"]]}
    main="prefix_all_decision_b50";keys=[main,"prefix_state_decision_b50","causal_all_decision_b50","last_all_decision_b50"]
    stats={k:{p:evaluate(rs,yp[k],rec) for p,rs in populations.items()} for k in keys}
    out=dict(design="Post-lock sensitivity analysis. Uniformly permute call locations among four held-out native starts within each task and hidden intervention, preserving the exact observed retry count and landmark in every stratum. Exact finite null distribution by convolution; paired task bootstrap on actual minus expected native goal count. No refit or new native trajectories.",policies=stats)
    p=S/"stratified_calls.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(out,indent=1)+"\n");tmp.replace(p)
    print({k:(v["goals"],v["exact_expected_goals_at_identical_cell_budgets"],v["exact_null_tail_probability_ge_observed"]) for k,v in stats[main].items()})
if __name__=="__main__":main()
