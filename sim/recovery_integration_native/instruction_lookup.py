"""Fit a source-only task-identity clock and score its selected measured physical alternatives."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


CHOICES = ("carry","early_active","late_active")


def fit(source,dest):
    raw=source.read_bytes();data=json.loads(raw);groups=defaultdict(list)
    for r in data["source"]:
        utility=[data["returns"][r["id"]][choice] for choice in CHOICES]
        groups[r["meta"]["instruction"]].append(utility)
        groups["*"].append(utility)
    counts={k:np.sum(v,axis=0).tolist() for k,v in groups.items()}
    plan={k:CHOICES[int(np.argmax(v))] for k,v in counts.items()}
    assert sum(len(v) for k,v in groups.items() if k!="*")==60
    lock=dict(choices=CHOICES,task_success_counts=counts,schedule_by_instruction=plan,
              source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
              rule="Choose largest total in that exact instruction's calibration starts. Resolve ties in the fixed order carry, early, late. For a new instruction use the pooled calibration winner.",
              scope="Secondary baseline specified after the main option aggregate was known. Fitting reads only the 60 independent source calibration histories and no target endpoints.")
    dest.write_text(json.dumps(lock,indent=2)+"\n")


def score(root):
    lock_path=root/"intent/instruction_lookup_lock.json";lock=json.loads(lock_path.read_text())
    plan=lock["schedule_by_instruction"];rows=[]
    for case in json.loads((root/"protocol.json").read_text())["rows"]:
        if case["split"]!="test":continue
        rid=case["id"];instruction=case["meta"]["instruction"];choice=plan.get(instruction,plan["*"])
        path=root/"test/sealed"/(rid+"_carry.npz") if choice=="carry" else root/"intent/test"/choice/(rid+".npz")
        with np.load(path) as data:
            elected=choice!="carry" and int(data["fork"])>=0
            success=int(data["success"])
        row=dict(id=rid,instruction=instruction,source_instruction=instruction in plan,choice=choice,
                 elected=elected,success=success)
        for method in ("signed","direct"):
            with np.load(root/"intent/test"/method/(rid+".npz")) as data:
                row[method]=int(data["success"])
                when=int(data["fork"])
                row[method+"_choice"]="carry" if when<0 else ("early_active" if when==int(data["early"]) else "late_active")
        rows.append(row)
    summary={}
    for group,part in (("all",rows),("source_instructions",[r for r in rows if r["source_instruction"]]),
                       ("new_instructions",[r for r in rows if not r["source_instruction"]])):
        summary[group]=dict(n=len(part),calls=sum(r["elected"] for r in part),
                            lookup=sum(r["success"] for r in part),signed=sum(r["signed"] for r in part),
                            direct=sum(r["direct"] for r in part))
        for method in ("signed","direct"):
            dif=np.array([r[method]-r["success"] for r in part]);tasks=np.array([r["instruction"] for r in part])
            group_means=[dif[tasks==t].mean() for t in sorted(set(tasks))]
            draws=np.random.default_rng(397).choice(group_means,(10000,len(group_means)),replace=True).mean(1)
            summary[group][method+"_vs_lookup"]=dict(same_schedule=sum(r[method+"_choice"]==r["choice"] for r in part),
                gained=int((dif>0).sum()),lost=int((dif<0).sum()),delta=float(dif.mean()),task_cluster_95=np.quantile(draws,[.025,.975]).tolist())
    result=dict(summary=summary,rows=rows,source_plan_lock=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                execution="Lookup outcomes are reconstructed from actual matched carry and forced-option physics. Signed and direct were independently deployed live.")
    (root/"intent/instruction_lookup.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="mode",required=True)
    f=s.add_parser("fit");f.add_argument("source",type=Path);f.add_argument("output",type=Path)
    a=s.add_parser("score");a.add_argument("root",type=Path);args=p.parse_args()
    if args.mode=="fit":fit(args.source,args.output)
    else:score(args.root)
