"""Score native whole goals and physical acquisition with paired scene-level uncertainty."""
from collections import defaultdict
from pathlib import Path
import argparse,fcntl,hashlib,json
import numpy as np


def first(flag):
    indices=np.flatnonzero(flag)
    return int(indices[0])if len(indices)else None


def one(file):
    with np.load(file,allow_pickle=False) as f:
        T=int(f["steps"]);cmd=f["a"];terms=f["terminals"];goals=json.loads(str(f["goals"]))
        assert f["q"].shape==(T,8)and cmd.shape==(T,7) and f["img"].shape==(T,) and np.isin(cmd[:,6],[-1,1]).all()
        launch=f["launch"];props=f["proposal"]
        assert np.array_equal(launch,np.arange(0,T,10)) and np.array_equal(cmd,np.concatenate([p[:10] for p in props])[:T])
        rise=f["rise"];fingers=f["finger"];grasp=f["grasp"];assert len(rise)==len(grasp)==len(fingers)==T+1
        other=np.setdiff1d(np.arange(grasp.shape[1]),np.union1d(terms,f["receivers"]));lift=grasp&(rise>=.025)
        hit=lift[:,terms].any(1);contact=fingers[:,terms].any((1,2));catch=grasp[:,terms].any(1);all_held=bool(lift[:,terms].any(0).all())if len(terms)else None
        native_goal=bool(f["success"]);tag=str(f["actor"]);kind,seed=tag.rsplit("_",1)
        rec=dict(file=file.name,suite=str(f["suite"]),task=int(f["task"]),init=int(f["init"]),seed=int(seed),kind=kind,tag=tag,
                 exposure=str(f["exposure"]),instruction=str(f["task_name"]),task_index=int(f["task_index"]),goals=goals,
                 subject_names=f["objects"][terms].tolist(),start=f["start"].tolist(),steps=T,calls=len(launch),success=native_goal,
                 has_subject=bool(len(terms)),contact=bool(contact.any()),grasp=bool(catch.any()),lift=bool(hit.any()),all_subjects_lifted=all_held,
                 first_contact=first(contact),first_grasp=first(catch),first_lift=first(hit),other_held_lift=bool(lift[:,other].any()),
                 first_close=first(cmd[:,6]>0),jaw_transitions=int((cmd[1:,6]!=cmd[:-1,6]).sum()),
                 final_clauses=f["clauses"][-1].astype(int).tolist(),weight=str(f["checkpoint"]),lock=str(f["lock"]))
    return rec


def rates(rows):
    n=len(rows);eligible=[r for r in rows if r["has_subject"]];f=lambda key:sum(r[key] for r in eligible)
    return dict(trials=n,successes=sum(r["success"] for r in rows),attempts=sum(r["first_close"]is not None for r in eligible),eligible=len(eligible),
                contact=f("contact"),grasp=f("grasp"),held_lift_25mm=f("lift"),all_named_held=f("all_subjects_lifted"),
                other_held_on_named_cases=f("other_held_lift"),goal_cases_without_movable_subject=n-len(eligible),
                actions=sum(r["steps"]for r in rows),planner_calls=sum(r["calls"]for r in rows))


def paired(rows,reference,treatment,metric="success",eligible=False):
    key=lambda r:(r["suite"],r["task"],r["init"],r["seed"])
    a={key(r):r for r in rows if r["kind"]==reference and (r["has_subject"]or not eligible)}
    b={key(r):r for r in rows if r["kind"]==treatment and (r["has_subject"]or not eligible)}
    shared=sorted(a.keys()&b.keys());groups=defaultdict(list);won=lost=0
    for k in shared:
        diff=int(b[k][metric])-int(a[k][metric]);groups[k[:2]].append(diff);won+=diff>0;lost+=diff<0
    if not groups:return None
    # Whole native tasks are resampled; fit seeds/repeated starts remain together.
    lengths=np.array([len(v)for v in groups.values()]);sums=np.array([sum(v)for v in groups.values()])
    rng=np.random.default_rng(701);draw=rng.integers(0,len(groups),(5000,len(groups)))
    samples=sums[draw].sum(1)/lengths[draw].sum(1)
    signs={r:sum(int(b[k][metric])-int(a[k][metric]) for k in shared if k[-1]==r)for r in sorted({k[-1]for k in shared})}
    return dict(arms=[reference,treatment],metric=metric,n=len(shared),tasks=len(groups),wins=won,losses=lost,ties=len(shared)-won-lost,
                rate_difference=(won-lost)/len(shared),task_cluster_ci95=np.quantile(samples,[.025,.975]).tolist(),net_by_fit_seed=signs,
                differing_starts=[list(k)+[int(a[k][metric]),int(b[k][metric])]for k in shared if a[k][metric]!=b[k][metric]])


def _score(root,partial=False):
    spec=json.loads((root/"protocol.json").read_text());cache=root/"score_cache";cache.mkdir(exist_ok=True)
    rows=[]
    for p in sorted((root/"native").glob("*.npz")):
        memo=cache/(p.stem+".json")
        if not memo.exists():
            rec=one(p);memo.write_text(json.dumps(rec))
        rows.append(json.loads(memo.read_text()))
    unique=lambda r:(r["suite"],r["task"],r["init"],r["seed"],r["kind"])
    expected={(c["suite"],c["task"],c["init"],s,k)for c in spec["cases"] for s in spec["seeds"]for k in spec["variants"]}
    actual={unique(r)for r in rows};assert len(rows)==len(actual)and actual<=expected
    if not partial:assert expected==actual,(len(expected-actual),sorted(expected-actual)[:3])
    starts=defaultdict(set)
    for r in rows:starts[(r["suite"],r["task"],r["init"])].add(tuple(r["start"]))
    mismatches={str(k):list(v)for k,v in starts.items() if len(v)>1}
    variants=sorted({r["kind"]for r in rows});segments={k:[r for r in rows if k=="all"or k in (r["exposure"],r["suite"])]for k in ("all","familiar","unseen","spatial","object","goal","10")}
    groups={s:{k:rates([r for r in sub if r["kind"]==k])for k in variants}for s,sub in segments.items()}
    byseed={str(s):{k:rates([r for r in rows if r["kind"]==k and r["seed"]==s]) for k in variants}for s in spec["seeds"]}
    comps=[("causal","bidi"),("gru","causal"),("gru","bidi"),("bidi","goal_memory"),("goal_memory","correspond"),("correspond","binding"),("binding","binding_state"),("binding_state","binding_action")]
    diffs={s:[val for a,b in comps for m in ("success","lift") if (val:=paired(sub,a,b,m,m=="lift"))] for s,sub in segments.items()}
    outcome=dict(expected=len(expected),observed=len(rows),complete=expected==actual,starts=len(starts),start_mismatches=mismatches,
                 groups=groups,by_seed=byseed,contrasts=diffs,protocol=hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest(),
                 native_definition="Placement or multi-clause completion is the native task success byte. Acquisition requires a movable BDDL subject, bilateral named-object grasp and concurrent >=25 mm vertical rise. 'Other held' excludes named subjects and destination objects; it does not imply a wrong action.")
    for name,content in (("native_scores.json",outcome),("rows.json",rows)):
        dest=root/name;tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(content,indent=2));tmp.replace(dest)
    return outcome


def score(root,partial=False):
    with (root/"measurement.mutex").open("a")as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        return _score(root,partial)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();out=score(a.root,a.partial);print(out["observed"],"of",out["expected"],"physical runs;",len(out["start_mismatches"]),"start groups to inspect")
