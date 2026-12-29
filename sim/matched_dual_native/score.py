"""Verify native command execution and report results using all matched task identities."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

from protocol import MODES, REWARD_MODES, SUITES


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def out(path, obj):
    f = path.with_suffix(".part")
    f.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    f.replace(path)


def check(root, path, logged):
    name = str(path.relative_to(root))
    digest = sha(path)
    assert digest == logged[name]
    with np.load(path, allow_pickle=False) as row:
        n, tag = int(row["steps"]), str(row["tag"])
        initial = row["start"].tolist()
        acts, q, previous = row["a"], row["q"], row["prev"]
        cuts, plans = row["launch"], row["proposal"]
        assert len(initial) == 4 and len(set(initial)) >= 2
        assert acts.shape == (n,7) and q.shape == (n,8)
        assert not previous[0].any() and np.array_equal(acts[:-1], previous[1:])
        assert np.isfinite(acts).all() and np.isfinite(q).all()
        assert np.isin(acts[:,6],[-1., 1.]).all() and np.max(np.abs(acts)) <= 1
        assert plans.shape == (len(cuts),20,7) and cuts[0] == 0 and np.all(np.diff(cuts) > 0)
        index = np.searchsorted(cuts, np.arange(n), side="right") - 1
        age = np.arange(n) - cuts[index]
        assert np.array_equal(age, row["age"]) and np.array_equal(plans[index,age], acts)
        for view in ("front","wrist"):
            assert row[view].shape == (n,17,32) and np.isfinite(row[view]).all()
        assert len(row["img"]) == len(row["wrist_img"]) == n and row["state"].shape == (n,96)
        phases = []
        for t in range(0,n,20):
            launches = cuts[(cuts>=t)&(cuts<t+20)]-t
            assert launches[0] == 0 and len(launches)<=2
            if t+15<n:
                assert len(launches)==2
            if len(launches)==2:
                phase = int(launches[1])
                assert 5<=phase<=15
                if tag.startswith("fixed_") or tag.endswith("_at10") or tag in ("strong_fixed_11","mature_fixed_11"):
                    assert phase==10
                if tag=="constant6_11":
                    assert phase==6
                phases.append(phase)
        complete = n//20
        assert np.count_nonzero(cuts < complete*20)==2*complete
        native = int(row["success"])
        assert native == int(row["clauses"][-1].all())
        ids=row["terminals"].astype(int)
        grasp=row["grasp"][:,ids]
        held=grasp & (row["rise"][:,ids]>.025)
        locks=[root/d/(tag+".json") for d in ("locks","locks_next","locks_strong")]
        lock=next(path for path in locks if path.exists() and sha(path)==str(row["lock"]))
        assert sha(lock)==str(row["lock"])
        assert json.loads(lock.read_text())["training"]["sha256"]==str(row["weight_sha256"])
        return dict(path=name,sha256=digest,id=str(row["id"]),suite=str(row["suite"]),task=int(row["task"]),
                    init=int(row["init"]),tag=tag,start=initial,success=native,steps=n,queries=len(cuts),
                    complete_blocks=complete,partial_ticks=n%20,partial_queries=int(np.count_nonzero(cuts>=complete*20)),
                    selected_phases=phases,grasp=int(grasp.any()),lift=int(held.any()),has_native_target=bool(len(ids)),
                    frames=len(row["frames"]),exposure=str(row["exposure"]),weight_sha=str(row["weight_sha256"]))


def counts(rows):
    phases=list(itertools.chain.from_iterable(r["selected_phases"] for r in rows))
    return dict(n=len(rows),goals=sum(r["success"] for r in rows),steps=sum(r["steps"] for r in rows),
                calls=sum(r["queries"] for r in rows),complete_20_blocks=sum(r["complete_blocks"] for r in rows),
                calls_in_partial=sum(r["partial_queries"] for r in rows),
                target_cases=sum(r["has_native_target"] for r in rows),grasps=sum(r["grasp"] for r in rows),
                lifts=sum(r["lift"] for r in rows),second_phase_hist={i:phases.count(i) for i in range(5,16)})


def compare(records,a,b,indices):
    x={k:r for (p,k),r in records.items() if p==a and r["init"] in indices}
    y={k:r for (p,k),r in records.items() if p==b and r["init"] in indices}
    ids=sorted(x.keys()&y.keys())
    if not ids:
        return {}
    delta=np.array([x[k]["success"]-y[k]["success"] for k in ids]);rng=np.random.default_rng(1139)
    groups=sorted({(x[k]["suite"],x[k]["task"]) for k in ids})
    draws=rng.integers(len(groups),size=(10000,len(groups)))
    sums=np.array([sum(v for k,v in zip(ids,delta) if (x[k]["suite"],x[k]["task"])==g) for g in groups])
    sizes=np.array([sum((x[k]["suite"],x[k]["task"])==g for k in ids) for g in groups])
    interval=np.quantile(sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975])
    return dict(arms=[a,b],ordered_ids=ids,physical_pairs=len(ids),
                all_four_initial_equal=sum(x[k]["start"]==y[k]["start"] for k in ids),
                fingerprint_equal=sum(x[k]["start"][0]==y[k]["start"][0] for k in ids),
                mismatch={k:[i for i,(u,v) in enumerate(zip(x[k]["start"],y[k]["start"])) if u!=v]
                          for k in ids if x[k]["start"]!=y[k]["start"]},
                a=counts([x[k] for k in ids]),b=counts([y[k] for k in ids]),gains=int((delta>0).sum()),
                losses=int((delta<0).sum()),delta_pp=float(100*delta.mean()),task_cluster_95_pp=(100*interval).tolist())


def summarize(root):
    log={r["name"]:r["sha256"] for line in (root/"transfer.jsonl").read_text().splitlines() if line.strip()
         for r in [json.loads(line)]}
    cache = root/"audits"
    cache.mkdir(exist_ok=True)
    records={}
    for path in sorted((root/"trials").glob("*/*.npz")):
        key=str(path.relative_to(root))
        if key not in log:
            continue
        marker=cache/f"{path.parent.name}__{path.stem}.json"
        if marker.exists():
            row=json.loads(marker.read_text());assert row["sha256"]==log[key]
        else:
            row=check(root,path,log);out(marker,row)
        records[(row["tag"],row["id"])]=row
    tags=sorted({tag for tag,_ in records})
    totals={tag:{label:counts([r for (t,_),r in records.items() if t==tag and r["init"] in ix and
                              (g is None or r["exposure"]==g)]) for label,ix,g in
                [("first",[12],None),("second",[42],None),("pooled",[12,42],None),
                 ("first_familiar",[12],"familiar"),("first_long",[12],"withheld_long")]} for tag in tags}
    contrasts = []
    for s in (11,22,33):
        contrasts.extend((f"{a}_{s}",f"{b}_{s}") for a,b in (("turn","direct"),("turn","fixed"),("direct","fixed")))
    contrasts.extend([(f"mature_{a}_11",f"mature_{b}_11") for a,b in (("turn","direct"),("turn","fixed"),("direct","fixed"))])
    contrasts.extend([(f"{m}_11",f"{m}_11_at10") for m in ("turn","direct")])
    contrasts.extend([(f"{a}_11",f"{b}_11") for a,b in
                [(REWARD_MODES[0],REWARD_MODES[1]),(REWARD_MODES[0],"fixed"),(REWARD_MODES[1],"fixed"),
                 ("reward_final100_turn","reward_final100_direct"),("reward_own_turn","turn"),("reward_own_direct","direct"),
                 ("strong_turn","strong_direct"),("strong_turn","strong_fixed"),("strong_direct","strong_fixed")]])
    contrasts.extend([(a,"constant6_11") for a in ("reward_fixed_turn_11","reward_fixed_direct_11","fixed_11")])
    results={a+"_minus_"+b:{label:val for label,idx in (("first",[12]),("second",[42]),("pooled",[12,42]))
                             if (val:=compare(records,a,b,idx))} for a,b in contrasts if a in tags and b in tags}
    metrics=dict(trajectories=len(records),total_applied_controls=sum(r["steps"] for r in records.values()),
                 total_calls=sum(r["queries"] for r in records.values()),goals=totals,contrasts=results,
                 protocol=sha(root/"protocol.json"),budget_violation=0,
                 rows=[r for r in records.values()])
    out(root/"native_results.json",metrics)
    print(metrics["trajectories"], metrics["total_applied_controls"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
