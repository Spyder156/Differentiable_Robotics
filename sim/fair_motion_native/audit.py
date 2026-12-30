"""Independently verify action plans, native endpoints and exact donor interventions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from source_cadence import pattern as source_pattern


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".audit-part")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");tmp.replace(path)


def first(a,b):
    if not len(a):return None
    delta=(a!=b).reshape(len(a),-1).any(1)
    found=np.flatnonzero(delta)
    return int(found[0]) if len(found) else None


def validate_one(group,p,sha,registry):
    assert digest(p)==sha,p
    tag=p.parent.name;case=p.stem;clock=tag.split("_")[-1]
    if tag.endswith("_source_mean"):clock="source_mean"
    if tag.endswith("_source_shuffle"):clock="source_shuffle"
    with np.load(p,allow_pickle=False) as f:
        n=int(f["steps"]);a=f["a"];prev=f["prev"];q=f["q"]
        assert n>0 and a.shape==(n,7) and prev.shape==a.shape and q.shape==(n,8)
        assert case==str(f["id"]) and tag==str(f["tag"])
        assert np.array_equal(prev[1:],a[:-1]) and np.array_equal(prev[0],np.zeros(7))
        assert np.isfinite(a).all() and np.max(abs(a))<=1 and np.isin(a[:,6],[-1,1]).all()
        assert f["img"].shape==f["wrist_img"].shape==(n,) and f["start"].shape==f["end"].shape==(4,)
        ticks=f["launch"].astype(int);plans=f["proposal"]
        assert ticks.ndim==1 and ticks[0]==0 and np.all(np.diff(ticks)>0)
        assert plans.shape==(len(ticks),20,7)
        idx=np.searchsorted(ticks,np.arange(n),side="right")-1
        age=np.arange(n)-ticks[idx]
        assert np.array_equal(age,f["age"]) and np.array_equal(a,plans[idx,age])
        assert np.array_equal(f["frames"][:-1],np.arange(0,n,6)) and int(f["frames"][-1])==n
        assert len(f["rgb"])==len(f["wrist_rgb"])==len(f["frames"])
        flags=f["clauses"]
        assert len(flags)==n+1 and int(f["success"])==int(flags[-1].all())
        assert f["state"].shape==(n,96)
        source=json.loads(str(f["donor_link"]));pilot=str(f["study"])=="pilot"
        if not pilot:
            for name in ("front_tokens","wrist_tokens"):
                z=f[name];assert len(z)==n and z.ndim==3 and z.shape[1]==17 and np.isfinite(z).all()
            assert (np.diff(ticks)>=3).all() and (np.diff(ticks)<=20).all()
            if clock=="at10" or f"{tag.split('_')[0]}" in ("fixed","conventional"):
                assert np.array_equal(ticks,np.arange(0,n,10))
        else:
            for start in range(0,n,20):
                local=ticks[(ticks>=start)&(ticks<start+20)]-start
                assert local[0]==0 and len(local)<=2
                if start+15<n:assert len(local)==2
                if len(local)>1:
                    assert 5<=local[1]<=15
                    if clock in ("at6","at10"):assert local[1]==int(clock[2:])
        source_cycles=None;cycled_ticks=0
        if clock in ("rotated","donor","opposite"):
            expected_id=case if clock=="rotated" else str(f["donor"])
            if clock=="opposite":
                stem,sign=case.rsplit("_",1);expected_id=stem+("_yneg" if sign=="ypos" else "_ypos")
            assert source["id"]==expected_id
            mate=group/source["source"];assert mate.stem==expected_id
            # The original live tape is independently hashed once per group and checked below.
            with np.load(mate,allow_pickle=False) as donor:
                cuts=donor["launch"].astype(int)
                if pilot:
                    ds=(cuts[cuts%20!=0]%20).tolist()
                    actual_second=(ticks[ticks%20!=0]%20).tolist()
                    required=np.resize(ds,len(actual_second));assert np.array_equal(actual_second,required)
                    source_cycles=len(ds)*20
                else:
                    ds=np.diff(cuts).tolist() or [10]
                    assert ds==source["durations"]
                    if clock=="rotated":
                        shift=max(1,len(ds)//2)%len(ds);ds=ds[shift:]+ds[:shift]
                    expected=[0]
                    while expected[-1]<n:expected.append(expected[-1]+ds[(len(expected)-1)%len(ds)])
                    assert np.array_equal(ticks,expected[:-1])
                    source_cycles=sum(ds)
                assert int(donor["task"])==int(f["task"]) and str(donor["suite"])==str(f["suite"])
                assert float(donor["dy"])==(-1 if clock=="opposite" else 1)*float(f["dy"])
                assert (int(donor["init"])!=int(f["init"]))==(clock=="donor")
            assert source["source_sha256"] and (not pilot or source["durations"]==(cuts[cuts%20!=0]%20).tolist())
            cycled_ticks=max(0,n-source_cycles)
        if clock in ("source_mean","source_shuffle"):
            assert source["kind"]==clock and len(source["sources"])==6
            ds=source_pattern(source)
            expected=[0]
            while expected[-1]<n:expected.append(expected[-1]+ds[(len(expected)-1)%len(ds)])
            assert np.array_equal(ticks,expected[:-1])
        if "candidate_tick" in f:
            cand=f["candidate_tick"].astype(int);scores=f["scores"]
            assert np.all(np.diff(cand)>0) and np.array_equal(np.flatnonzero(np.isfinite(scores)),cand)
            assert np.max(abs(f["candidate_replay"]-scores[cand]))<2e-5
            ss=f["candidate_surface"];assert ss.shape==(len(cand),3,96)
            cutoff=f["candidate_threshold"];assert np.array_equal(f["scores"][cand]>cutoff,np.isin(cand,ticks))
        ids=f["terminals"].astype(int)
        grasp=f["grasp"][:,ids];held=grasp&(f["rise"][:,ids]>.025)
        onset=np.flatnonzero(grasp.any(1)) if len(ids) else []
        lift=np.flatnonzero(held.any(1)) if len(ids) else []
        lock=group/"locks"/(tag+".json");assert digest(lock)==str(f["lock"])
        lk=json.loads(lock.read_text());assert lk["registry"]==registry
        row=dict(id=case,tag=tag,suite=str(f["suite"]),task=int(f["task"]),init=int(f["init"]),dy=float(f["dy"]),
                 exposure=str(f["exposure"]),clock=clock,study=str(f["study"]),steps=n,calls=len(ticks),launch=ticks.tolist(),
                 success=int(f["success"]),named_target=bool(len(ids)),grasp=int(bool(len(onset))),lift=int(bool(len(lift))),
                 first_grasp=int(onset[0]) if len(onset) else None,first_lift=int(lift[0]) if len(lift) else None,
                 start=f["start"].tolist(),end=f["end"].tolist(),elapsed=np.diff(ticks).tolist(),passed_initials=lk["model_sha256"],
                 source=source["source"] if source and "source" in source else None,source_sha=(source or {}).get("source_sha256"),
                 donor_available_ticks=source_cycles,extrapolated_ticks=cycled_ticks,
                 shadow_ticks=int(f["shadow_ticks"]) if "shadow_ticks" in f else 0,
                 path=str(p.relative_to(group)),sha256=sha,lock=str(f["lock"]))
        shift=json.loads(str(f["shift"]))
        if row["dy"] and n>22:
            assert shift is not None and shift["pose_rotation_unchanged"] and shift["velocity_unchanged"]
            move=np.asarray(shift["immediately_after"])-np.asarray(shift["before"])
            assert np.allclose(move,[0,row["dy"],0],atol=1e-9) and shift["first_changed_observation"]==23
            assert shift["target"] in f["objects"][ids].tolist()
            row["measured_postshift"]=shift["measured_next"]
        return row


def measure_lineage(a,b):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        n=min(int(x["steps"]),int(y["steps"]))
        tx=x["launch"];ty=y["launch"];ax=np.isin(np.arange(n),tx);ay=np.isin(np.arange(n),ty)
        branch=first(ax,ay);prefix=n if branch is None else branch
        k=min(n,prefix+1)
        obs={name:first(x[name][:k],y[name][:k]) for name in ("img","wrist_img","q")}
        movement=first(x["a"][:prefix],y["a"][:prefix])
        start=x["start"].tolist()==y["start"].tolist()
        return dict(id=str(x["id"]),same_start=start,first_changed_clock=branch,first_changed_command=first(x["a"][:n],y["a"][:n]),
                    preclock_command_difference=movement,sensor_before_election=obs,strict=start and movement is None and not any(v is not None for v in obs.values()),
                    common_risk_ticks=n,calls_a_in_common=int(ax.sum()),calls_b_in_common=int(ay.sum()),
                    same_calls_in_common=bool(ax.sum()==ay.sum()),by5=int(np.sum(ax!=ay)),goals=[int(x["success"]),int(y["success"])])


def audit(group,top,logs,full=False):
    source_registry=digest(top/"protocol.json");cache=group/"audits";rows={}
    for p in sorted(group.glob("trials/*/*.npz")):
        key=str(p.relative_to(top));sha=logs.get(key)
        if sha is None:continue
        fp=cache/p.parent.name/(p.stem+".json")
        if full or not fp.exists():r=validate_one(group,p,sha,source_registry);write(fp,r)
        else:r=json.loads(fp.read_text());assert r["sha256"]==sha
        rows[(r["tag"],r["id"])]=r
    for r in rows.values():
        if r["source"]:
            ref=group/r["source"];src=rows.get((ref.parent.name,ref.stem))
            if src:assert src["sha256"]==r["source_sha"]
    return rows


def index(top):
    logs={}
    for log in top.rglob("transfers_*.jsonl"):
        for line in log.read_text().splitlines():
            try:item=json.loads(line)
            except json.JSONDecodeError:continue
            k=str((log.parent/item["name"]).relative_to(top))
            if k in logs:assert logs[k]==item["sha256"],k
            logs[k]=item["sha256"]
    return logs


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--full",action="store_true")
    a=p.parse_args();logs=index(a.root)
    for trials in sorted(a.root.rglob("trials")):
        if trials.is_dir():print(trials.parent,len(audit(trials.parent,a.root,logs,a.full)),flush=True)
