"""Audit channel assignment, common observed histories and named native grasp/placement."""
from itertools import combinations
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np

MODES=("ema_ema","raw_ema","ema_raw","raw_raw")
EVENTS=("target_touch","target_grasp","held_lift","target_rise","wrong_grasp")


def load_base(root):
    sys.path.insert(0,str(root/"code"))
    spec=importlib.util.spec_from_file_location("frozen_bandwidth_score",root/"code/score.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def measures(trace):
    terms=trace["terminals"];n=len(trace["a"]);queries=trace["ticks"]
    left,right=str(trace["condition"]).split("_")
    j=np.arange(n);qrows=j//10;slot=j%10
    cmd=trace[left+"_plan"][qrows,slot].copy();cmd[:,6]=trace[right+"_plan"][qrows,slot,6]
    assert np.array_equal(queries,np.arange(0,n,10)) and np.array_equal(cmd,trace["a"])
    assert bool(trace["clauses"][-1].all())==bool(trace["success"])
    assert len(trace["grasp"])==n+1
    raw=trace["raw_plan"];ema=trace["ema_plan"];delta=raw-ema
    native_delta=delta[qrows,slot]
    wrong=[i for i in range(len(trace["objects"])) if i not in terms and i not in trace["receivers"]]
    source_touch=trace["finger"][:,terms].any(axis=(1,2)) if len(terms) else None
    events={"target_touch":source_touch,"target_grasp":trace["grasp"][:,terms].any(1),
            "held_lift":(trace["grasp"][:,terms]&(trace["rise"][:,terms]>=.025)).any(1),
            "target_rise":(trace["rise"][:,terms]>=.025).any(1),
            "wrong_grasp":trace["grasp"][:,wrong].any(1)}
    event_times={k:first(v) if len(terms) else None for k,v in events.items()}
    pad_radius=trace["pad"].max(axis=2).min(axis=1) if len(terms) else None
    closed=cmd[:,6]>0;switch=np.flatnonzero(np.diff(np.r_[False,closed]))
    target_contact_query=source_touch[queries] if len(terms) else np.zeros(len(queries),bool)
    out=dict(success=int(trace["success"]),steps=n,queries=len(queries),slots=n,
             candidate_jaw_disagreements=int(np.count_nonzero(native_delta[:,6])),
             same_history_ten_slot_jaw_disagreements=int(np.count_nonzero(delta[:,:,6])),
             contact_queried=int(target_contact_query.sum()),target_contact_jaw_flips=int(np.count_nonzero(delta[target_contact_query,:,6])),
             arm_translation_abs=float(abs(native_delta[:,:3]).mean()),arm_rotation_abs=float(abs(native_delta[:,3:6]).mean()),
             first_candidate_jaw_difference=first(native_delta[:,6]!=0),first_candidate_arm_difference=first((native_delta[:,:6]!=0).any(1)),
             first_command_close=first(closed),gripper_switch_ticks=switch.tolist(),prior_gripper_changes=len(switch),
             objects=trace["objects"].tolist(),targets=trace["objects"][terms].tolist(),
             target_eligible=bool(len(terms)),task_name=str(trace["task_name"]),goals=json.loads(str(trace["goals"])),
             events=event_times,first_touch_xyz=trace["q"][min(event_times["target_touch"],n-1),:3].tolist() if event_times["target_touch"] is not None else None)
    close=out["first_command_close"]
    near=None if pad_radius is None else first(pad_radius<=.02)
    out["first_near_both_pads_20mm"]=near
    out["both_pads_near20"]=None if pad_radius is None else int(near is not None)
    out["max_pad_distance_at_first_close_mm"]=None if close is None or pad_radius is None else float(pad_radius[close]*1000)
    out["first_near_minus_first_close"]=None if close is None or near is None else near-close
    for k in EVENTS:out[k]=int(event_times[k] is not None) if len(terms) else None
    return out


def shared(a,b):
    n=min(len(a["a"]),len(b["a"]))
    mismatch=(a["a"][:n]!=b["a"][:n]);t=first(mismatch.any(1));upto=t if t is not None else n
    qa=np.concatenate((a["q"],a["end_q"][None]));qb=np.concatenate((b["q"],b["end_q"][None]))
    ia=np.r_[a["img"],a["end_img"].reshape(1)];ib=np.r_[b["img"],b["end_img"].reshape(1)]
    common_plans=np.flatnonzero(a["ticks"]<=upto);common_plans=common_plans[common_plans<len(b["ticks"])]
    exact=(np.array_equal(qa[:upto+1],qb[:upto+1]) and np.array_equal(ia[:upto+1],ib[:upto+1])
           and all(np.array_equal(a[k][common_plans],b[k][common_plans])for k in ("raw_plan","ema_plan"))
           and (t is not None or (len(a["a"])==len(b["a"]) and a["end"]==b["end"])))
    return dict(prefix_exact=bool(exact),prefix_controls=upto,common_queries=len(common_plans),first_change=t,
                first_arm=first(mismatch[:,:6].any(1)),first_jaw=first(mismatch[:,6]),
                first_ee_above_1mm=first(np.linalg.norm(qa[:n+1,:3]-qb[:n+1,:3],axis=1)>.001),
                first_measured_aperture_above_1mm=first(abs(abs(qa[:n+1,-2:]).sum(1)-abs(qb[:n+1,-2:]).sum(1))>.001),
                common_controls=n,full_action_trace_equal=t is None and len(a["a"])==len(b["a"]))


def compare(base,rows,high,low,metric):
    eligible=[r for r in rows if r["modes"][high][metric] is not None]
    vals=[r["modes"][high][metric]-r["modes"][low][metric] for r in eligible]
    return dict(wins=vals.count(1),losses=vals.count(-1),ties=vals.count(0),estimate=base.stats(eligible,vals))


def summarize(root):
    base=load_base(root)
    from protocol import checksum,save
    study=root/"channels";spec=json.loads((study/"protocol.json").read_text());rows=[];files={}
    for case in spec["cases"]:
        key=base.key(case);modes={};traces={}
        for arm in MODES:
            p=study/"native"/f"{key}_{arm}.npz";files[p.stem]=checksum(p)
            with np.load(p)as v:
                assert v["protocol"]==checksum(study/"protocol.json") and int(v["seed"])==case["seed"]
                t={k:v[k]for k in v.files if k!="rgb"};traces[arm]=t;modes[arm]=measures(t)
        assert all(np.array_equal(t["start"],traces[MODES[0]]["start"])for t in traces.values())
        prefix={f"{a} vs {b}":shared(traces[a],traces[b])for a,b in combinations(MODES,2)}
        rows.append(dict(**case,key=key,modes=modes,prefix=prefix))
    assert len(rows)==36 and len(files)==144
    total={};paired={};effects={};audit=[]
    for r in rows:
        audit.extend([(r["key"],k)for k,v in r["prefix"].items()if not v["prefix_exact"]])
    for tag,seed in [("primary",11),("replication",22)]:
        rr=[r for r in rows if r["seed"]==seed];total[tag]={};paired[tag]={};effects[tag]={}
        for arm in MODES:
            z=[r["modes"][arm] for r in rr];agg={}
            for m in ("success","both_pads_near20","target_touch","target_grasp","held_lift","target_rise","wrong_grasp"):
                selected=[r for r in rr if r["modes"][arm][m] is not None]
                agg[m]=base.stats(selected,[r["modes"][arm][m]for r in selected])
            for m in ("slots","queries","candidate_jaw_disagreements","same_history_ten_slot_jaw_disagreements","contact_queried","target_contact_jaw_flips"):
                agg[m]=sum(v[m]for v in z)
            agg["native_arm_translation_mae"]=float(np.average([v["arm_translation_abs"]for v in z],weights=[v["steps"]for v in z]))
            total[tag][arm]=agg
        for a,b in [("raw_ema","ema_ema"),("ema_raw","ema_ema"),("raw_raw","ema_ema"),("raw_ema","ema_raw"),("raw_raw","raw_ema"),("raw_raw","ema_raw")]:
            paired[tag][a+" minus "+b]={m:compare(base,rr,a,b,m)for m in ("success","both_pads_near20","target_touch","target_grasp","held_lift","target_rise","wrong_grasp")}
        for m in ("success","target_touch","target_grasp","held_lift"):
            kept=[r for r in rr if r["modes"]["ema_ema"][m] is not None]
            values=np.array([[r["modes"][a][m]for a in MODES]for r in kept])
            ee,re,er,rrv=values.T
            effects[tag][m]={"arm_raw_minus_ema":base.stats(kept,(re-ee+rrv-er)/2),
                             "jaw_raw_minus_ema":base.stats(kept,(er-ee+rrv-re)/2),
                             "interaction":base.stats(kept,rrv-re-er+ee)}
    save(study/"rows.json",rows)
    save(study/"scores.json",dict(trajectories=len(files),ticks=sum(v["steps"]for r in rows for v in r["modes"].values()),
         graded_queries=sum(v["queries"]for r in rows for v in r["modes"].values()),
         trials=len(rows),prefix_comparisons=6*len(rows),prefix_controls=sum(v["prefix_controls"]for r in rows for v in r["prefix"].values()),
         mismatches=audit,totals=total,paired=paired,factorial=effects,files=files))

if __name__=="__main__":
    summarize(Path(sys.argv[1]))
