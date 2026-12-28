"""Separate acquisition evidence from the condition-specific frequency of grasp success."""
import collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from bank import R
from observer import SPECS
from report import diff
from train import savejson


def source_priors(train):
    counts=collections.defaultdict(lambda:np.zeros(2,int))
    for r in train:
        y=r["held_by_decision"]
        for k in (("all",),("condition",r["mode"]),("task",r["task"]),("both",r["task"],r["mode"])):
            counts[k]+=[int(y),1]
    def lap(k):
        a,n=counts[k];return (a+1)/(n+2)
    def lookup(r):
        global_p=lap(("all",));p=lap(("condition",r["mode"]));cell=counts.get(("both",r["task"],r["mode"]));t=counts.get(("task",r["task"]))
        return dict(global_prevalence=global_p,condition_prevalence=p,
               instruction_prevalence=(t[0]+5*global_p)/(t[1]+5) if t is not None else global_p,
               instruction_condition=(cell[0]+5*p)/(cell[1]+5) if cell is not None else p)
    return lookup,{"|".join(k):v.tolist() for k,v in counts.items()}

def pair_scores(labels,scores,p):
    i,j=p.T;d=(labels[i]-labels[j])*(scores[i]-scores[j]);return np.where(abs(d)<1e-6,.5,(d>0).astype(float))

def main():
    data=json.loads((R/"physics_inventory.json").read_text());rows=[json.loads(t) for t in (R/"manifest.jsonl").read_text().splitlines()]
    physical={r["id"]:r for r in data["episodes"]};get,counts=source_priors([r for r in data["episodes"] if r["split"]=="train"])
    answer={};destination=R/"stratified";destination.mkdir(exist_ok=True)
    for split in ("newlayout","newtask"):
        rr=[r for r in rows if r["split"]==split];ids=[r["id"] for r in rr];index={k:j for j,k in enumerate(ids)}
        y=np.array([int(physical[i]["held_by_decision"]) for i in ids]);task=np.array([r["task_name"] for r in rr]);mode=np.array([r["mode"] for r in rr])
        probs=[get(physical[i]) for i in ids]
        predictors={k:(np.array([p[k] for p in probs]),np.ones(len(rr),bool)) for k in probs[0]}
        for name in SPECS:
            seeds=[]
            for seed in (11,22,33):
                with np.load(R/"scores"/split/(name+"_s"+str(seed))/"scores.npz") as f:
                    assert f["ids"].tolist()==ids;seeds.append(f["decision"])
            predictors[name]=(np.mean(seeds,0),np.ones(len(rr),bool))
        for name in ("raw","proprio","commands","causal_all_s11","prefix_all_s11","orthogonal_causal_all_s11","shuffled_causal_all_s11"):
            with np.load(R/"turn_retrieval"/(name+"_"+split+".npz")) as f:
                assert f["ids"].tolist()==ids;predictors["turn_"+name]=(f["turn"],f["valid_turn"])
        for method in ("causal_all","prefix_all","orthogonal_causal_all","orthogonal_prefix_all","shuffled_causal_all","uniform_causal_all"):
            with np.load(R/"turn_ensembles"/(method+"_"+split+".npz")) as f:
                assert np.array_equal(f["ids"],ids);predictors["turn_ensemble_"+method]=(f["turn"],f["valid_turn"])
        cells=collections.defaultdict(list)
        for ix,r in enumerate(rr):cells[(r["task_name"],r["case"],r["target_idx"],r["mode"])].append(ix)
        candidates=len(cells);opposite={k:np.array([(i,j) for i in v if y[i] for j in v if not y[j]],int).reshape(-1,2) for k,v in cells.items()}
        nominal=np.array([(index[r["nominal_id"]],index[r["id"]]) for r in data["pairs"] if r["split"]==split and r["opposite"]],int)
        result={}
        for name,(s,legal) in predictors.items():
            subgroup={k:pp[legal[pp].all(1)] for k,pp in opposite.items()}
            usable={k:v for k,v in subgroup.items() if len(v)}
            by_condition={}
            for m in ("all",*sorted(set(mode))):
                uds=sorted(k for k in usable if m=="all" or k[-1]==m)
                if not uds:by_condition[m]=dict(eligible_strata=0,n_pairs=0);continue
                pp=np.concatenate([usable[k] for k in uds],0);w=pair_scores(y,s,pp)
                cellw=np.array([pair_scores(y,s,usable[k]).mean() for k in uds])
                by_condition[m]=dict(eligible_strata=len(uds),possible_strata=sum(m=="all" or k[-1]==m for k in cells),
                    n_pairs=len(w),pair_weighted=diff(w,np.full_like(w,.5),task[pp[:,0]]),
                    equally_weighted_strata=diff(cellw,np.full_like(cellw,.5),np.array([k[0] for k in uds])),
                    source_tasks=sorted(set(k[0] for k in uds)))
            directional={}
            good=legal[nominal].all(1)
            for tag,mask in (("all",good),("hit_to_miss",good&(y[nominal[:,0]]>0)),("miss_to_hit",good&(y[nominal[:,0]]==0))):
                pp=nominal[mask];w=pair_scores(y,s,pp)
                directional[tag]=diff(w,np.full_like(w,.5),task[pp[:,0]])
            balanced=np.mean([directional[k]["first"] for k in ("hit_to_miss","miss_to_hit")]) if all(directional[k] for k in ("hit_to_miss","miss_to_hit")) else None
            result[name]=dict(ordinary_auc=float(roc_auc_score(y[legal],s[legal])) if len(set(y[legal]))==2 else None,
                     within_condition=by_condition,matched_direction=directional,equal_direction_rank=balanced)
        answer[split]=dict(n=len(y),groups=candidates,methods=result)
    savejson(destination/"results.json",dict(train_counts=counts,held_out=answer,smoothing="Global, condition Laplace 1/1; task with five global-prior pseudoexamples; task×condition with five condition-prior pseudoexamples. Unseen task falls back to condition or global as applicable."))
    (R/"stratified.complete").touch()

if __name__=="__main__":
    import fcntl,time
    with (R/"stratified_run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while not (R/"turn_ensembles.complete").exists():time.sleep(4)
        if not (R/"stratified.complete").exists():main()
