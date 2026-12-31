"""Produce a small portable score index with checksums of the local case-level audits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args();root=args.root
    inputs={}
    def read(relative):
        file=root/relative
        with file.open("rb") as f:inputs[relative]=hashlib.file_digest(f,"sha256").hexdigest()
        return json.loads(file.read_text())

    pace={}
    for dataset,file in (("primary","foundation/raw/test_audit.json"),("reserve","foundation/raw/reserve_audit.json"),
                         ("confirmation","confirmation/raw/confirmation_audit.json")):
        report=read(file)
        pace[dataset]={k:v for k,v in report.items() if k!="cases"}
    studies=read("foundation/raw/allocation/audit.json")
    studies.update(read("confirmation/raw/allocation/confirmation_audit.json"))
    studies.update(read("foundation/raw/allocation/noise_audit.json"))
    groups=defaultdict(list)
    allocation={}
    for split,study in studies.items():
        allocation[split]={k:v for k,v in study.items() if k!="rows"}
        if split=="noise":continue
        for row in study["rows"]:
            groups[(row["suite"],row["task"])].append([row["arms"][k]["success"] for k in ("turn","fixed5","state","task_schedule")])
    counts=np.asarray(list(groups.values()))
    assert counts.shape==(40,15,4)
    idx=np.random.default_rng(57).integers(0,len(groups),(20000,len(groups)))
    pooled={}
    for j,control in enumerate(("fixed5","state","task_schedule"),1):
        diff=counts[:,:,0]-counts[:,:,j]
        pooled[control]=dict(gains=int((diff==1).sum()),losses=int((diff==-1).sum()),
                            difference_pp=float(100*diff.mean()),task_interval_pp=(100*np.quantile(diff.mean(1)[idx].mean(1),[.025,.975])).tolist())
    allocation["pooled_distinct_starts"]=dict(n=600,instructions=40,layouts_per_instruction=15,
            goals=dict(zip(("turn","fixed5","state","task_schedule"),counts.sum((0,1)).tolist())),turn_minus_control=pooled)
    native=read("motor/scores.json")["score"]
    for f in ("foundation/raw/fixed5_repeatability.json","foundation/raw/test_clauses.json","confirmation/raw/confirmation_clauses.json",
              "foundation/raw/test_deadline.json","confirmation/raw/confirmation_deadline.json","pacing/factorial.json",
              "pacing/extensions/report.json","pacing/confirmation/verified.json","pacing/queue_correction/verified.json","pacing/final_verified.json",
              "forks/summary.json","forks/final_receipt.json","motor/consequence/test_scores.json","motor/consequence/repeat_scores.json","motor/delivery.json"):
        read(f)
    payload=dict(released_checkpoint="pi05_libero",unit="native whole-instruction success before the suite horizon",
                 pacing=pace,query_allocation=allocation,miniature_training=native,input_sha256=inputs)
    args.output.write_text(json.dumps(payload,indent=2)+"\n")


if __name__=="__main__":main()
