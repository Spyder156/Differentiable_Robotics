"""Fit on source and validation branches, then replay a sealed decision on both measured terminal futures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def store(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def vision(now, past):
    # prefix[-1] is the unperturbed image at this exact decision instant. This is a
    # counterfactual for a shifted object and is explicitly excluded from features.
    prev, before = past[-2].astype(float), past[-3].astype(float)
    residual = np.abs(now[::2, ::2].astype(float) - np.clip(2*prev-before,0,255)).mean(-1)/255
    blocks = residual.reshape(4,32,4,32).mean(axis=(1,3))
    return np.r_[blocks.ravel(),residual.mean(),np.percentile(residual,[90,95,99,99.7]),blocks.max()]


def load_row(root, part, key):
    stem = key.rsplit("_s",1)[0]
    with np.load(root/"prefixes"/(stem+".npz"),allow_pickle=False) as p:
        with np.load(root/("branches_"+part)/(key+"_late.npz"),allow_pickle=False) as late, np.load(root/("branches_"+part)/(key+"_early.npz"), allow_pickle=False) as early:
            at=int(p["at"]); assert at==int(late["at"])==int(early["at"])==int(p["query"][-1])+2
            assert str(late["post"])==str(early["post"])
            for k in ("decision_rgb","decision_wrist","decision_q"):assert np.array_equal(late[k],early[k])
            is_shock=int(key[-1]);assert abs(json.loads(str(late["meta"]))["amount"]-0.065*is_shock)<1e-6
            scores=vision(late["decision_rgb"],p["rgb"])
            wrist=vision(late["decision_wrist"],p["wrist"])
            plan=p["plan"][-1]
            extra=np.r_[plan[:2,:3].mean(0),plan[2:,:3].mean(0),plan[2:,:3].std(0),
                        plan[:,6].min(),plan[:,6].max(),late["decision_q"][2],np.diff(late["decision_q"][-2:])]
            q=[f["queries"] for f in (late,early)]
            for queries,offset in zip(q,(8,0)):
                assert queries[0]==at+offset and np.array_equal(queries[1:],np.arange(at+10,queries[-1]+1,8))
            return dict(key=key,task=stem.split("_i")[0],shock=is_shock,x=np.r_[scores,wrist,extra],
                        geo=bool(p["geo"][-1]<=2),eligible=bool(late["eligible"]),
                        success=np.array([late["success"],early["success"]],int),
                        steps=np.array([late["n"],early["n"]],int),
                        calls=np.array([len(p["query"])+len(queries) for queries in q],int))


def bank(h,split):
    reads=[h/"dec28_clock"]
    if split=="train":reads.append(h/"dec29_path_clock")
    rows=[]
    for root in reads:
        for p in sorted((root/("branches_"+split)).glob("*_late.npz")):
            rows.append(load_row(root,split,p.stem.removesuffix("_late")))
    assert len({r["key"] for r in rows})==len(rows)=={"train":80,"val":16,"test":48}[split]
    assert all(x["eligible"] for x in rows)
    return rows


def standard(x, mean, std):
    return np.clip((x-mean)/std,-8,8)


def solve(w,y):
    return np.linalg.solve(w.T@w+20*np.eye(w.shape[1]), w.T@(y-y.mean()))


def score(row, model):
    x=standard(row["x"],model["mean"],model["std"])
    return {k:float(x@np.asarray(v)+model["intercept"][k]) for k,v in model["coef"].items()}


def select(rows, choice):
    keys=("success","steps","calls")
    return {k:int(sum(r[k][int(v)] for r,v in zip(rows,choice))) for k in keys}


def fit(h,out):
    train=bank(h,"train");val=bank(h,"val")
    assert not {r["task"] for r in train}&{r["task"] for r in val}
    raw=np.stack([r["x"] for r in train]);mean=raw.mean(0);std=raw.std(0).clip(.002)
    X=standard(raw,mean,std)
    shock=np.array([r["shock"] for r in train])
    delta=np.array([r["success"][1]-r["success"][0] for r in train])
    steps=np.array([r["steps"][0]-r["steps"][1] for r in train])
    ys={"detect":shock,"return":delta,"efficiency":delta+steps/1000}
    m=dict(mean=mean.tolist(),std=std.tolist(),coef={k:solve(X,y).tolist() for k,y in ys.items()},
           intercept={k:float(y.mean()) for k,y in ys.items()})
    sc=[score(r,m) for r in train];sv=[score(r,m) for r in val]
    menu=[("late","always_late",0),("early","always_early",0)]
    for k in ys:
        for q in (.25,.5,.75):
            cut=float(np.quantile([s[k] for s in sc],q))
            for direction in ("above","below"):
                menu.append((k,direction,cut))
    def rank(item):
        name,d,t=item
        votes=[vote(s,name,d,t) for s in sv]
        result=select(val,votes)
        return (-result["success"],result["steps"],sum(votes),menu.index(item))
    best=min(menu,key=rank)
    decision=dict(model=m,selected=best,recognition_cut=float(np.median([s["detect"] for s in sc])),
                  train=[r["key"] for r in train],validation=[r["key"] for r in val],validation_menu=[
                    dict(rule=v,success=-rank(v)[0],steps=rank(v)[1],early=rank(v)[2]) for v in menu],
                  description="CPU ridge penalty 20, regularized physical return, tie-break by applied duration. Matched opportunity early/late; threshold chosen on validation only.",
                  previous_public_aggregates="Previously scored retrospective bank. Held-out results known at aggregate level; no new prospective rollout.",
                  training_early_only=int((delta>0).sum()),training_late_only=int((delta<0).sum()),source_code_sha=digest(Path(__file__)))
    store(out/"sealed_fit.json",decision)


def vote(scores,name,direction,threshold):
    if direction.startswith("always"):return direction=="always_early"
    return scores[name]>threshold if direction=="above" else scores[name]<threshold


def auc(labels,scores):
    pos,neg=scores[labels==1],scores[labels==0]
    cmp=pos[:,None]-neg[None,:]
    return float(np.mean((cmp>0)+.5*(cmp==0)))


def replay(h,out):
    m=read(out/"sealed_fit.json");assert m["source_code_sha"]==digest(Path(__file__))
    test=bank(h,"test");keys=[r["key"] for r in test]
    assert not {k.rsplit("_i",1)[0] for k in m["train"]+m["validation"]}&{r["task"] for r in test}
    sc=[score(r,m["model"]) for r in test]
    det=np.array([s["detect"] for s in sc]);sh=np.array([r["shock"] for r in test])
    y=np.stack([r["success"] for r in test]);delta=y[:,1]-y[:,0]
    late=np.zeros(len(test),bool);forced=np.ones(len(test),bool)
    detectors=det>m["recognition_cut"]
    policy={"keep_to_10":late,"refresh_at_2":forced,"issued_GeoAAC_binary":np.array([r["geo"] for r in test]),
            "detect_then_refresh":detectors,"source_selected":np.array([vote(s,*m["selected"]) for s in sc]),"hindsight_goal_only":delta>0}
    path=h/"dec29_path_clock"
    with np.load(path/"inputs.npz",allow_pickle=False) as inp:
        key=inp["key"].tolist();src=inp["split"]=="train";ix=np.array([key.index(k) for k in keys])
        assert np.array_equal(inp["success"][ix],y)
        for kind in ("geometry","direct"):
            fits=[]
            for seed in (11,22,33):
                with np.load(path/"models"/f"full_{kind}_{seed}_ordered1.npz",allow_pickle=False) as f:
                    expected=np.zeros(len(src),bool);expected[f["src"]]=True
                    assert np.array_equal(src,expected);fits.append(f["score"])
            avg=np.mean(fits,axis=0)
            policy["full_"+kind]=avg[ix]>np.median(avg[src])
    stats={}
    task=np.array([r["task"] for r in test]);idx=np.arange(len(test));bootstrap=np.random.default_rng(422).integers(8,size=(20000,8))
    for name,choice in policy.items():
        stats[name]={}
        for typ,sel in (("all",np.ones(len(sh),bool)),("sham",sh==0),("shift",sh==1)):
            kept=[r for r,keep in zip(test,sel) if keep];c=choice[sel]
            b=y[idx,choice.astype(int)]-y[:,0]
            task_effect=[b[sel&(task==k)].mean() for k in np.unique(task)]
            stats[name][typ]=dict(n=len(kept),early=int(c.sum()),**select(kept,c),
                        gained_against_carry=int((b[sel]>0).sum()),lost_against_carry=int((b[sel]<0).sum()),
                        interval_pp=(100*np.quantile(np.array(task_effect)[bootstrap].mean(1),[.025,.975])).tolist())
    ids={r["key"]:i for i,r in enumerate(test)}
    matched=[(i,ids[r["key"][:-1]+"1"]) for i,r in enumerate(test) if r["shock"]==0]
    assert len(matched)==24
    matches=[]
    for i,j in matched:
        matches.append(dict(start=keys[i][:-3],score_change=float(det[j]-det[i]),
              effect_sham=int(delta[i]),effect_shift=int(delta[j]),
              detector_changed=bool(detectors[i]!=detectors[j]),
              **{k+"_changed":bool(c[i]!=c[j]) for k,c in policy.items() if k in ("source_selected","full_geometry","issued_GeoAAC_binary")}))
    with (out/"branches.csv").open("w",newline="") as f:
        fields=["key","detector","late_goal","early_goal","late_steps","early_steps",*policy]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,r in enumerate(test):
            w.writerow(dict(key=r["key"],detector=det[i],late_goal=y[i,0],early_goal=y[i,1],late_steps=r["steps"][0],early_steps=r["steps"][1],**{k:int(c[i]) for k,c in policy.items()}))
    deployed=read(path/"summary.json")
    ans=dict(fit_sha=digest(out/"sealed_fit.json"),heldout_task_names=8,physical_starts=24,decisions=48,
             sham_vs_shift_auc=auc(sh,det),correct_detector=int((detectors==sh).sum()),pairs=matches,retrospective=stats,
             deployed_earlier_study=deployed["native"],deployed_verified_blocks=deployed["verified_blocks"],
             controls=dict(pre_branch_robot_movement="Identical physics and robot history within each branch pair; external target moved 65 mm or sham. Both branches actually ran to task success or timeout.",
                clock="Replace the plan at its second or tenth control. Both make one scheduled query before the shared query at control 12 and then query every eight. Total episode calls vary with trajectory length.",
                geometry="Issued-plan GeoAAC binary maps the authors' k to early when k<=2. Its live competitor uses the published readout inside the same two-query quota. No separate GeoAAC checkpoint was trained in this audit."))
    store(out/"replay.json",ans)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","replay"));ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (fit if a.stage=="fit" else replay)(a.archive,a.out)
