"""Audit terminal credit and stage choices for a single shared temporal policy."""
import json
from pathlib import Path
import sys

import numpy as np

from third_recovery_score import contrast, film, read, save, sha


BRANCHES=("carry","early_retry","late_retry")
MODELS=("angle_true","direct_true","angle_intact","magnitude_true")


def verify_prefix(a,b,t):
    assert str(a["initial"])==str(b["initial"])
    assert min(len(a["actions"]),len(b["actions"]))>=t
    for field,n in (("actions",t),("q",t+1),("truth_positions",t+1),("truth_grasp",t+1),("truth_touch",t+1),("truth_clauses",t+1)):
        assert np.array_equal(a[field][:n],b[field][:n]),(field,t)
    aa=a["frames"]<=t;bb=b["frames"]<=t
    for field in ("frames","rgb","wrist"):
        assert np.array_equal(a[field][aa],b[field][bb]),(field,t)


def summarize(rows):
    goals=np.array([[r["outcomes"][k] for k in BRANCHES] for r in rows],bool)
    ids=np.arange(len(rows));tasks=np.array([r["task_name"] for r in rows])
    held=np.array([r["heldout"] for r in rows])
    branches={m:np.array([BRANCHES.index(r["choices"][m]) for r in rows],int) for m in MODELS}
    issued={}
    for m in MODELS:
        early=np.array([r["early_utilities"][m]>0 for r in rows])
        late=np.array([r["late_utilities"][m]>0 for r in rows])
        assert np.array_equal(branches[m],np.where(early,1,np.where(late,2,0)))
        issued[m]=(early,late)
    for j,k in enumerate(BRANCHES):branches["always_"+k]=np.full(len(rows),j)
    groups={}
    for scope,mask in (("all",np.ones(len(rows),bool)),("represented",~held),("heldout",held)):
        if not mask.any():continue
        rates={}
        for m,path in branches.items():
            q=goals[ids,path];freq=np.bincount(path[mask],minlength=3)
            blind=0.
            for t in np.unique(tasks[mask]):
                cell=(tasks==t)&mask
                share=np.bincount(path[cell],minlength=3)/cell.sum()
                blind+=float((goals[cell].sum(0)*share).sum())
            rates[m]=dict(n=int(mask.sum()),goals=int(q[mask].sum()),early=int(freq[1]),late=int(freq[2]),
                never=int(freq[0]),blind_matched_by_instruction=blind,
                vs_carry=contrast(q[mask],goals[mask,0],tasks[mask]))
            if m in issued:
                early,late=issued[m]
                e=goals[ids,early.astype(int)];l=goals[ids,2*late.astype(int)]
                rates[m].update(early_only_goals=int(e[mask].sum()),late_only_goals=int(l[mask].sum()),
                        shared_policy_vs_early_only=contrast(q[mask],e[mask],tasks[mask]))
        g,d=(goals[ids,branches[m]][mask] for m in ("angle_true","direct_true"))
        v=goals[mask]
        groups[scope]=dict(models=rates,primary=contrast(g,d,tasks[mask]),oracle=int(v.any(1).sum()),
            unique_successful_branch={k:int((v[:,i]&(v.sum(1)==1)).sum()) for i,k in enumerate(BRANCHES)},
            all_tie=int((v.min(1)==v.max(1)).sum()),early_late_different=int((v[:,1]!=v[:,2]).sum()))
    return groups


def run(study):
    base=study/"encoder_ablation"
    root=base/"recovery_timing"
    model=base/"sensor_readout/timing"
    lock=read(model/"decision_lock.json")
    predfile=model/"decisions.json"
    assert lock["decisions_sha256"]==sha(predfile) and not lock["new_branch_outcomes_accessed"]
    assert lock["weight_lock_sha256"]==sha(model/"weight_lock.json") and lock["causal_lookup_sha256"]==sha(model/"causal_lookup.json")
    assert (root/"native_goals.json").is_file()
    physical=read(root/"native_goals.json")
    cases=[json.loads(v) for v in (root/"cases.jsonl").read_text().splitlines() if v.strip()]
    cases=[c for c in cases if c["split"]=="test"]
    predict={r["id"]:r for r in read(predfile)["rows"]}
    assert len(cases)==len(predict)==len(physical)==54 and set(predict)==set(physical)
    media=root/"reader/frames";media.mkdir(parents=True,exist_ok=True)
    rows=[];hashes={};prefix_controls=0;new_controls=0
    for c in cases:
        key=c["id"]
        early=base/"recovery_early/test"
        later=root/"test"
        paths=[early/"branches"/(key+"_carry.npz"),early/"branches"/(key+"_decision.npz"),later/"branches"/(key+"_late_retry.npz")]
        for f in paths:hashes[str(f.relative_to(base))]=sha(f)
        with np.load(paths[0]) as cont,np.load(paths[1]) as er,np.load(paths[2]) as lr:
            e=int(read(early/"receipts"/(key+"_prefix.json"))["decision"])
            l=int(read(later/"receipts"/(key+"_prefix.json"))["decision"])
            assert 0<e<l and int(er["started"])==e and int(lr["started"])==l and int(cont["started"])==-1
            verify_prefix(cont,er,e);verify_prefix(cont,lr,l)
            prefix_controls+=e+l;new_controls+=len(lr["actions"])
            v=predict[key]
            assert set(v["choices"])==set(MODELS)
            for m in MODELS:
                assert np.isfinite(v["early_utilities"][m]) and np.isfinite(v["late_utilities"][m])
            native={k:bool(z["goal"]) for k,z in zip(BRANCHES,(cont,er,lr))}
            assert all(native[k]==bool(physical[key][k]) for k in BRANCHES)
            with np.load(early/"prefix"/(key+".npz")) as pre:words=str(pre["instruction"])
            movies={name:film(z,key,name,media) for name,z in zip(BRANCHES,(cont,er,lr))}
            rows.append({**c,"instruction":words,"t_early":e,"t_late":l,"outcomes":native,
                         "early_utilities":v["early_utilities"],"late_utilities":v["late_utilities"],"choices":v["choices"],"movies":movies})
    results=dict(histories=len(rows),futures=3*len(rows),additional_native_futures=len(rows),
        additional_applied_controls=new_controls,verified_prefix_controls=prefix_controls,
        model_lock_sha256=sha(model/"decision_lock.json"),groups=summarize(rows))
    save(root/"case_records.json",rows)
    save(root/"independent_scores.json",results)
    save(root/"verified_native_digests.json",hashes)
    data=dict(rows=rows,result=results)
    template=Path(__file__).with_name("timing_tree_view.html").read_text()
    (root/"reader/index.html").write_text(template.replace("/*DATA*/null",json.dumps(data,separators=(",",":")).replace("</","<\\/")))
    print(json.dumps(results["groups"]["all"]["primary"],indent=2))


if __name__=="__main__":run(Path(sys.argv[1]))

