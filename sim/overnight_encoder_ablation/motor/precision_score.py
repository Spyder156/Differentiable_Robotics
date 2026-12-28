"""Separate precision-caused command differences on shared inputs from later physical divergence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from design import ARMS,SEEDS,atomic,sha
from measure import one,paired,rates
from prefixes import compare


def first(mask):
    rows=np.flatnonzero(mask);return int(rows[0]) if len(rows) else None


def contrast(a_path,b_path,scale):
    with np.load(a_path) as a,np.load(b_path) as b:
        aa={k:a[k]for k in ("start","q","a","img")};bb={k:b[k]for k in aa}
        result=compare(aa,bb);j=result["identical_joint_commands"];n=min(len(aa["a"]),len(bb["a"]));same=min(j+1,n)
        taps={name:bool(aa["start"][i]==bb["start"][i])for i,name in enumerate(("physics","exterior","wrist","measured_state"))}
        qfirst=first(np.any(aa["q"][:n]!=bb["q"][:n],axis=1));qabs=np.abs(aa["q"][:same]-bb["q"][:same])
        eligible=np.flatnonzero(a["launch"]<same);p=a["proposal"][eligible].astype("f");v=b["proposal"][eligible].astype("f")
        plan_d=np.any(p!=v,axis=(1,2));k=first(plan_d)
        za=a["z"][:same].astype("f");zb=b["z"][:same].astype("f")
        native_rms=np.sqrt(np.mean((za-zb)**2,axis=1));motor_rms=np.sqrt(np.mean(((za-zb)/scale)**2,axis=1))
        result.update(start_components=taps,predivergence_frames=same,full_proposals_on_shared_inputs=len(eligible),first_different_proposal_tick=int(a["launch"][eligible[k]])if k is not None else None,
                      proposal_max_abs=float(np.abs(p-v).max()),first_different_measured_q_tick=qfirst,max_q_difference_through_first_action=float(qabs.max()),shared_inputs_median_compact_feature_rms=float(np.median(native_rms)),shared_inputs_median_motor_standardized_feature_rms=float(np.median(motor_rms)),
                      first_different_applied_tick=j if j<n else None,first_applied_arm_max_abs=float(np.abs(aa["a"][j,:6]-bb["a"][j,:6]).max())if j<n else 0.,first_applied_jaw_changed=bool(aa["a"][j,6]!=bb["a"][j,6])if j<n else False,
                      all_actions_equal=bool(np.array_equal(aa["a"],bb["a"])),terminal_fingerprint_equal=bool(a["end"]==b["end"]))
        return result


def interaction(rows):
    table={(r["arm"],r["kind"],r["suite"],r["task"],r["init"],r["seed"]):r["success"]for r in rows}
    by_task=defaultdict(list)
    for arm,precision,suite,task,init,seed in table:
        if arm!="ordered"or precision!="fp32":continue
        k=(suite,task,init,seed)
        if all((a,p,*k)in table for a in ARMS for p in ("fp32","bf16")):
            d= int(table["ordered","fp32",*k])-int(table["ordered","bf16",*k])-int(table["static","fp32",*k])+int(table["static","bf16",*k])
            by_task[suite,task].append(d)
    if not by_task:return None
    counts=np.array([len(v)for v in by_task.values()]);total=np.array([sum(v)for v in by_task.values()])
    g=np.random.default_rng(5322);sample=g.integers(len(total),size=(5000,len(total)))
    return dict(n=int(counts.sum()),tasks=len(counts),rate_difference=float(total.sum()/counts.sum()),task_cluster_ci95=np.quantile(total[sample].sum(1)/counts[sample].sum(1),[.025,.975]).tolist())


def run(root,partial=False):
    import torch
    plan=json.loads((root/"camera_precision/protocol.json").read_text());rows=[];audit=[]
    for arm in ARMS:
        base=root/arm;study=root/"camera_precision"/arm
        for seed in SEEDS:
            tag=f"{arm}_fp32_{seed}";canon=f"{arm}_{seed}";weight=base/"models"/(canon+".pt")
            lock=study/"locks"/(tag+".json");parent=base/"locks"/(canon+".json")
            if not lock.exists():
                if not partial:raise FileNotFoundError(lock)
                continue
            values=json.loads(lock.read_text());original=sha(parent);lh=sha(lock);wh=sha(weight);assert values["weights"]==wh and values["canonical"]==original
            scale=torch.load(weight,map_location="cpu",weights_only=True)["state"]["vs"].numpy().astype("f")
            for case in plan["cases"]:
                prefix=f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}_"
                a=base/"native"/(prefix+canon+".npz");b=study/"native"/(prefix+tag+".npz")
                if not b.exists():
                    if not partial:raise FileNotFoundError(b)
                    continue
                assert a.exists()
                for key,p,ref in (("bf16",a,original),("fp32",b,lh)):
                    r=one(p);assert r["weight"]==wh and r["lock"]==ref
                    rows.append(dict(r,arm=arm,kind=key))
                audit.append(dict(**case,seed=seed,arm=arm,**contrast(a,b,scale)))
    miss=[r for r in audit if not(all(r["start_components"].values())and r["shared_prefix_q_equal"]and r["shared_prefix_front_equal"])]
    groups={}
    for name in ("all","familiar","unseen","spatial","goal","object","10"):
        group=[v for v in rows if name=="all"or name in (v["exposure"],v["suite"])]
        summary={}
        for arm in ARMS:
            r=[v for v in group if v["arm"]==arm];flag={(w["suite"],w["task"],w["init"],w["seed"])for w in miss if w["arm"]==arm}
            safe=[v for v in r if (v["suite"],v["task"],v["init"],v["seed"])not in flag]
            doses=[v for v in audit if v["arm"]==arm and(name=="all"or name in (v["exposure"],v["suite"]))]
            changed=[v["first_different_applied_tick"]for v in doses if v["first_different_applied_tick"] is not None]
            summary[arm]=dict(rates={p:rates([v for v in r if v["kind"]==p])for p in ("bf16","fp32")},
                              paired={metric:dict(all=paired(r,"bf16","fp32",metric,metric!="success"),exact=paired(safe,"bf16","fp32",metric,metric!="success"))for metric in ("success","grasp","lift")},
                              first_action_dose=dict(changed=len(changed),pairs=len(doses),median_first_tick=float(np.median(changed))if changed else None,
                              median_shared_input_motor_feature_rms=float(np.median([v["shared_inputs_median_motor_standardized_feature_rms"]for v in doses]))if doses else None,
                              any_jaw_at_first_difference=sum(v["first_applied_jaw_changed"]for v in doses)))
        groups[name]=dict(arms=summary,interaction=interaction(group))
    dest=root/"camera_precision";status=dict(additional_fp32_rollouts=len(audit),expected=480,complete=len(audit)==480,all_actually_executed=len(rows),prefix_failures=miss,groups=groups,first_difference_definition="Compare recorded q/front/proposals only through first applied-command divergence inclusive. Later q equality is reported as raw physical consequence, without matching crossed poses.")
    atomic(dest/"scores.json",status);atomic(dest/"prefixes.json",audit);atomic(dest/"rows.json",rows)
    if not partial:
        assert len(audit)==480 and len(rows)==960
        (root/"camera_precision.complete").write_text("480 new native runs and 480 frozen native reference paths scored\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();run(a.root,a.partial)
