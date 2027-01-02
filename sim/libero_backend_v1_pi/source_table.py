"""Export observed source episodes after both their likelihood and action tapes arrive."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from matched_source import ARMS, ids


FIELDS=("family","arm","seed","step","case_id","batch","success","control_steps","plans","initial_sha256",
        "checkpoint_sha256","law_sha256","raw_sha256","action_tape_sha256")


def make(root):
    old=root/"source_returns.csv"
    rows=[]
    previous={}
    if old.exists():
        with old.open() as stream:
            for r in csv.DictReader(stream):
                previous[r["arm"],r["step"],r["case_id"]]=r
    groups={}

    for p in sorted((root/"return_evidence").glob("*/step*/batch*/*.json")):
        if p.name=="update.json":continue
        arm,step,batch=p.relative_to(root/"return_evidence").parts[:3]
        if arm not in ARMS:continue
        group=(int(step[4:]),int(batch[5:]))
        if group not in groups:groups[group]=ids(root,*group)
        if groups[group] is None or p.stem not in groups[group]:continue
        item=json.loads(p.read_text())
        if "case" not in item or item.get("goal") is None:continue
        case=item["case"]
        key=(arm,str(int(step[4:])),case["id"])
        raw=p.with_suffix(".npz")
        tape=p.with_suffix(".summary.npz")
        if not raw.is_file() or not tape.is_file():continue
        prior=previous.get(key)
        if prior is not None and prior["raw_sha256"]==item["raw_sha256"] and prior["action_tape_sha256"]==item["compact_sha256"]:
            rows.append(prior)
            continue
        assert case["layout"] in (3,13,23,33)
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==item["raw_sha256"]
        assert hashlib.sha256(tape.read_bytes()).hexdigest()==item["compact_sha256"]
        assert bool(all(item["official_flags"]))==item["goal"]
        with np.load(tape,allow_pickle=False) as d:
            assert len(d["a"])==item["steps"] and len(d["open"])==item["draws"]
        rows.append(dict(family="pi05",arm=arm,seed=11,step=key[1],case_id=case["id"],
                         batch=batch, success=int(item["goal"]),control_steps=item["steps"],
                         plans=item["draws"],initial_sha256=item["initial"][0],checkpoint_sha256=item["model"],
                         law_sha256=item["behavior"],raw_sha256=item["raw_sha256"],action_tape_sha256=item["compact_sha256"]))
    tmp=old.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as dest:
        writer=csv.DictWriter(dest,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    tmp.replace(old)


if __name__=="__main__":make(Path(sys.argv[1]))
