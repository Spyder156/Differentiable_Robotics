"""Summarize registered native ground truth and independently test every controlled arm replay."""
import argparse
import csv
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np


def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def first(x):
    v=np.flatnonzero(x)
    return int(v[0]) if len(v) else None


def periods(mask,n):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]));out=np.zeros(len(mask),bool)
    for a,b in zip(edges[::2],edges[1::2]):
        if b-a>=n:out[a:b]=True
    return out


def measure(p):
    with np.load(p,allow_pickle=False) as d:
        arm=str(d["arm"]);suite=str(d["suite"]);terms=d["terminals"];objs=d["objects"].tolist()
        T=len(d["actions"]);q=d["q"];u=d["actions"];is_target=np.isin(np.arange(len(objs)),terms)
        wrong=np.flatnonzero(~(is_target|np.isin(np.arange(len(objs)),d["receivers"])))
        terms=list(terms);f=d["finger"].any(2);g=d["grasp"];lift=g&(d["rise"]>=.025)
        clauses=d["clauses"];goals=json.loads(str(d["goals"]));parity=json.loads(str(d["parity"]))
        placement=np.array([c[0] in ("on","in") for c in goals])
        progressed=~clauses[0]&clauses.any(0);placed=bool((progressed&placement).any())
        const=dict(key=p.stem.split("__")[0],arm=arm,suite=suite,task=int(d["task"]),init=int(d["init"]),variant=str(d["variant"]),
                   group="long" if suite=="10" else "unseen90" if suite=="90" else "familiar",goal=bool(d["goal"]),steps=T,place=placed,
                   source_goal=bool(d["expected"]),clauses=goals,initial=d["sim_start"].item(),camera=d["camera"].item(),
                   phase=int(d["intervention"]),arm_coordinates_intact=parity["arm_digest"]==parity["source_arm_digest"],
                   native_commands_exact=parity["command_digest"]==parity["source_command_digest"],
                   reset_exact=parity["start"],camera0_exact=parity["initial_camera"],robot0_exact=parity["initial_state"],
                   states_exact=parity["states"],camera_all_exact=parity["camera_all"],terminal_camera_exact=parity["terminal_camera"],
                   terminal_goal_exact=parity["terminal_goal"],source_duration_exact=parity["duration"],
                   goal_history_exact=parity["goal_history"],q_max_abs=parity["state_max_abs"])
        const["observable_exact"]=all(parity[v] for v in ("initial_camera","states","camera_all","terminal_camera","terminal_goal","duration")) and parity["goal_history"] is not False and const["native_commands_exact"]
        const["strict_exact"]=const["observable_exact"] and const["reset_exact"]
        const["has_movable_subject"]=bool(len(terms))
        const["targets"]=[objs[i] for i in terms]
        const["distractor_grasp_names"]=[objs[j] for j in wrong if g[:,j].any()]
        const["distractor_touch_names"]=[objs[j] for j in wrong if f[:,j].any()]
        const["fixture_contact_names"]=[str(n) for i,n in enumerate(d["fixtures"]) if d["fixed_finger"][:,i].any()]
        const["distractor_contact"]=bool(f[:,wrong].any());const["distractor_grasp"]=bool(g[:,wrong].any())
        const["receiver_grasp"]=bool(g[:,d["receivers"]].any())
        const["closed"]=bool(periods(u[:,6]>.5,5).any())
        if not terms:return const
        b=d["pad"].max(2).min(1)
        close=periods(u[:,6]>.5,5); near=b[:T]<=.035
        release=[]
        details=[]
        for j in terms:
            gr=g[:,j];up=lift[:,j];seen=up.cumsum()>0
            let_go=periods(seen&~gr,3)
            if let_go.any():release.append(objs[j])
            details.append(dict(target=objs[j],first_touch=first(f[:,j]),first_grasp=first(gr),first_held_lift=first(up),
                                first_release_after_lift=first(let_go),max_object_rise_mm=float(1000*d["rise"][:,j].max())))
        grasp=bool(g[:,terms].any());held=bool(lift[:,terms].any());ct=bool(f[:,terms].any())
        contacts=f[:,terms].any(1);both=g[:,terms].any(1);up=lift[:,terms].any(1)
        if placed:stage="placed"
        elif held:stage="lifted_without_placement"
        elif grasp:stage="grasped_without_held_lift"
        elif not near.any():stage="never_within_35mm"
        elif not (near&close).any():stage="near_without_overlapping_sustained_close"
        else:stage="near_and_closing_without_grasp"
        const.update(stage=stage,minimum_bilateral_surface_mm=float(1000*b[:T].min()),minimum_hand_to_target_origin_mm=float(1000*d["center"][:T,terms].min()),
                     near20=bool((b[:T]<=.020).any()),near35=bool(near.any()),near50=bool((b[:T]<=.050).any()),
                     close_near=bool((near&close).any()),first_close=first(close),closest= int(b[:T].argmin()),
                     min_during_close_mm=float(1000*b[:T][close].min()) if close.any() else None,
                     close_minus_closest=first(close)-int(b[:T].argmin()) if close.any() else None,
                     sustained_grasp3=any(periods(g[:,i],3).any() for i in terms),
                     sustained_lift3=any(periods(lift[:,i],3).any() for i in terms),
                     target_contact=ct,target_grasp=grasp,target_lift=held,target_release=bool(release),first_target_contact=first(contacts),
                     first_target_grasp=first(both),first_target_lift=first(up),n_targets_contacted=int(f[:,terms].any(0).sum()),
                     n_targets_grasped=int(g[:,terms].any(0).sum()),n_targets_lifted=int(lift[:,terms].any(0).sum()),per_object=details)
        return const


def pairs(root,rows):
    ledger=[]
    for key,rr in groups(rows,("key",)).items():
        cur={r["variant"]:r for r in rr}
        if "proximity" not in cur:continue
        assert set(cur)=={"normal","proximity","midpoint"}
        assert len({r["initial"] for r in rr})==len({r["camera"] for r in rr})==1
        with np.load(root/"result"/(key+"__normal.npz")) as a:
            for mode in ("proximity","midpoint"):
                v=cur[mode];n=cur["normal"]
                with np.load(root/"result"/(key+"__"+mode+".npz")) as b:
                    pos=v["phase"];count=min(len(a["actions"]),len(b["actions"]));assert np.array_equal(a["actions"][:count,:6],b["actions"][:count,:6])
                    dc=first(a["actions"][:count,6]!=b["actions"][:count,6])
                    limit=count if dc is None else dc
                    ok=all(np.array_equal(a[k][:limit+1],b[k][:limit+1]) for k in ("q","pos","pad","grasp","finger","clauses"))
                    if dc is not None:assert pos<=dc<pos+16
                    first_replayed=None if dc is None else int(dc)
                    qa=a["q"][:count+1];qb=b["q"][:count+1]
                    gap_a=np.abs(qa[:,6]-qa[:,7]);gap_b=np.abs(qb[:,6]-qb[:,7])
                    peak_jaw=float(1000*np.abs(gap_b-gap_a).max())
                    peak_hand=float(1000*np.linalg.norm(qb[:,:3]-qa[:,:3],axis=1).max())
                    near_n=a["pad"].max(2).min(1);ref=min(pos+16,len(near_n)-1)
                    outward=float(1000*(near_n[ref]-near_n[pos]))
                    ledger.append(dict(key=key,variant=mode,prefix_exact=ok,first_changed=first_replayed,all_arm_commands_identical=True,peak_jaw_gap_change_mm=peak_jaw,peak_hand_displacement_change_mm=peak_hand,nominal_target_clearance_shift_during_window_mm=outward,
                                       same_goal=n["goal"]==v["goal"],sustained_original_close=n["closed"],
                                       **{k:int(v[k])-int(n[k]) for k in ("target_contact","target_grasp","target_lift","target_release","place","goal")}))
    return ledger


def groups(rows,fields):
    out=defaultdict(list)
    for r in rows:out["/".join(str(r[k]) for k in fields)].append(r)
    return out


def summarize(rows):
    m=[r for r in rows if r["has_movable_subject"]]
    def n(key,ls):return int(sum(r[key] for r in ls))
    fields=("goal","place","strict_exact","observable_exact","reset_exact","camera0_exact","states_exact","terminal_goal_exact","source_duration_exact","camera_all_exact")
    metrics=("closed","near20","near35","near50","close_near","target_contact","target_grasp","target_lift","target_release",
             "distractor_contact","distractor_grasp","receiver_grasp","n_targets_lifted","sustained_grasp3","sustained_lift3")
    return dict(n=len(rows),movable=len(m),**{k:n(k,rows) for k in fields},**{k:n(k,m) for k in metrics},
                min_target_mm_median=float(np.median([r["minimum_bilateral_surface_mm"] for r in m])) if m else None,
                stages=dict(Counter(r["stage"] for r in m)),wrong_grasp_without_target=sum(r["distractor_grasp"] and not r["target_grasp"] for r in m))


def main(root,partial=False):
    primary=sorted((root/"result").glob("*.npz"));orig=sorted((root/"original_result").glob("*.npz"))
    if not partial:assert len(primary)==140 and len(orig)==18,(len(primary),len(orig))
    rows=[measure(p) for p in primary+orig]
    mainrows=[r for r in rows if not r["key"].startswith("original_")]
    donors=[r for r in rows if r["key"].startswith("original_")]
    normal=[r for r in mainrows if r["variant"]=="normal"]
    envs=groups([r for r in normal if r["arm"]!="pi05"],("suite","task","init"))
    for k,v in envs.items():
        if len(v)==2:assert len({r["initial"] for r in v})==len({r["camera"] for r in v})==1
    led=[] if partial else pairs(root,mainrows)
    name="partial" if partial else "summary"
    if not partial:
        for r in normal+donors:assert r["arm_coordinates_intact"] and r["source_duration_exact"]==r["native_commands_exact"]
    out=dict(n=len(rows),primary=len(primary),original=len(orig),main={k:summarize(v) for k,v in groups(mainrows,("arm","group","variant")).items()},
             controlled=led,paired_primary_states=sum(len(v)==2 for v in envs.values()),
             original_host={k:summarize(v) for k,v in groups(donors,("arm","group")).items()},
             exact_original_and_primary={k:summarize(v) for k,v in groups([r for r in normal+donors if r["strict_exact"]],("arm","group")).items()},
             original_and_primary_observable={k:summarize(v) for k,v in groups([r for r in normal+donors if r["observable_exact"]],("arm","group")).items()},
             per_task={k:summarize(v) for k,v in groups(normal,("arm","suite","task")).items()})
    (root/(name+".json")).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if not partial:
        (root/"per_trial.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        keys=sorted(set().union(*(r.keys() for r in rows))-{"per_object","clauses"})
        with (root/"trials.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(rows)
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);ap.add_argument("--partial",action="store_true");args=ap.parse_args()
    out=main(args.root,args.partial);print("archived",out["n"],"matched native starts",out["paired_primary_states"])
