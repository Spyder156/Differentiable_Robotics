"""Separate task rhythm and physical timing value at the achieved intervention budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

SALTS={"permutation":77731,"prospective":35800}
def register(root):
    spec=dict(methods=["signed","direct"],choice=["carry","early_active","late_active"],salts=SALTS,n_permutations=10000,
        source_fixed="Pick largest source calibration whole-goal count, ties in order carry/early/late.",
        source_random="Use each trained gate's source calibration rates of early and late conditional on not firing; no target labels or estimated test rates.",
        same_task_random="Within each held-out instruction reassign the observed calls of the corresponding gate to different physical starts while preserving the exact early and late intervention counts and their eligibility.",
        oracle="Maximize native whole-goal with the same early, late and carry assignment counts; report global and task-conditional upper bounds, plus unconstrained oracle.",
        caveat="Equal elective interruption counts. A policy can still execute a different number of ordinary ten-step proposals if its completion time changes.")
    out=root/"intent/chance_protocol.json";out.write_text(json.dumps(spec,indent=2)+"\n")

def max_assignment(y,ok,counts):
    slots=np.repeat(np.arange(3),counts);score=y[:,slots].astype(float);score[~ok[:,slots]]=-1000
    ii,jj=linear_sum_assignment(-score);assert (score[ii,jj]>=0).all()
    return int(score[ii,jj].sum())

def assess(root):
    proto=json.loads((root/"protocol.json").read_text());ids=[r["id"]for r in proto["rows"]if r["split"]=="test"]
    lookup={r["id"]:r["task_name"]for r in proto["rows"]};groups=np.array([lookup[k]for k in ids]);names=["carry","early_active","late_active"]
    receipt=json.loads((root/"intent/gates/gate_audit.json").read_text());assert (root/"intent/gates/weights_lock.json").exists()
    src=receipt["learned_option"]["source_outcome_counts"];totals=[src["always_carry"],src["always_early"],src["always_late"]]
    y=[];eligible=[];actual={k:[]for k in ("signed","direct")};live={k:[]for k in actual}
    for k in ids:
        vals=[];valid=[]
        for mode in names:
            path=root/"test/sealed"/(k+"_carry.npz")if mode=="carry"else root/"intent/test"/mode/(k+".npz")
            with np.load(path)as f:vals.append(int(f["success"]));valid.append(mode=="carry"or int(f["fork"])>=0)
        y.append(vals);eligible.append(valid)
        for model in actual:
            with np.load(root/"intent/test"/model/(k+".npz"))as data:
                fork=int(data["fork"]);pick=0 if fork<0 else 1 if fork==int(data["early"]) else 2
                actual[model].append(pick);live[model].append(int(data["success"]))
    y=np.array(y);ok=np.array(eligible);ix=np.arange(len(y));best=int(np.argmax(totals))
    result=dict(ids=ids,source_fixed=names[best],source_selected_fixed_target=int(y[:,best].sum()),
          unconstrained_oracle=int(np.max(np.where(ok,y,-1000),axis=1).sum()),groups=sorted(set(groups.tolist())),methods={})
    rng=np.random.default_rng(SALTS["permutation"]);ix_groups=[np.flatnonzero(groups==g)for g in sorted(set(groups.tolist()))]
    for model,picks in actual.items():
        picks=np.asarray(picks);values=y[ix,picks];count=np.bincount(picks,minlength=3)
        e,l=receipt["learned_option"][model]["source_early_rate"],receipt["learned_option"][model]["source_conditional_late_rate"]
        pe=e*ok[:,1];pl=(1-pe)*l*ok[:,2];pd=(1-pe-pl)
        expectation=float((pd*y[:,0]+pe*y[:,1]+pl*y[:,2]).sum())
        chosen=[]
        for i,k in enumerate(ids):
            seed=int(hashlib.sha256(f"{SALTS['prospective']}:{model}:{k}".encode()).hexdigest()[:8],16)
            draw=np.random.default_rng(seed).random();chosen.append(1 if draw<pe[i]else 2 if draw<pe[i]+pl[i]else 0)
        attainable_groups=sum(max_assignment(y[g],ok[g],np.bincount(picks[g],minlength=3))for g in ix_groups)
        random_goals=np.zeros(10000,dtype=int)
        for g in ix_groups:
            # With missing opportunities, retain their eligibility strata exactly.
            for et,lt in ((0,0),(0,1),(1,0),(1,1)):
                sub=g[(ok[g,1]==et)&(ok[g,2]==lt)]
                if not len(sub):continue
                perm=np.argsort(rng.random((len(random_goals),len(sub))),axis=1);choices=picks[sub][perm]
                random_goals+=y[sub[None,:],choices].sum(1)
        realized=np.asarray(live[model]);result["methods"][model]=dict(elective=int(count[1:].sum()),early=int(count[1]),late=int(count[2]),
            executed_goals=int(realized.sum()),matched_branch_goals=int(values.sum()),
            reproduction_differences=int((realized!=values).sum()),source_rate_random_expected=expectation,
            source_rate_random_once=int(y[ix,chosen].sum()),source_rate_random_once_calls=int(np.count_nonzero(chosen)),
            same_task_same_calls_expected=float(random_goals.mean()),same_task_same_calls_95=np.quantile(random_goals,[.025,.975]).tolist(),
            same_task_same_calls_oracle=attainable_groups,global_same_calls_oracle=max_assignment(y,ok,count))
    dest=root/"intent/chance_results.json";dest.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result["methods"],indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["register","score"]);p.add_argument("root",type=Path);a=p.parse_args()
    register(a.root)if a.mode=="register"else assess(a.root)
