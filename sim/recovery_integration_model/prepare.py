"""Lock the registered source support using only source episode files and native outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()


def build(native,output):
    design=json.loads((native/"protocol.json").read_text())
    rows=[r for r in design["rows"]if r["split"]=="source"]
    assert len(rows)==60 and len(set(r["id"]for r in rows))==60
    selected=[];returns={};seen={};unavailable=[]
    for row in rows:
        key=row["id"];returns[key]={}
        for arm in design["arms"]:
            p=native/"source/branches"/f"{key}_{arm}.npz"
            with np.load(p)as f:
                n=len(f["a"]);goal=int(f["success"]);returns[key][arm]=goal
                assert goal in (0,1)
                if arm in ("early_retry","late_retry") and goal:
                    tick=int(f["early" if arm=="early_retry" else "late"])
                    if not 0<=tick<n:
                        unavailable.append([key,arm]);continue
                    selected.append(dict(id=key,arm=arm,filename=p.name,sha256=digest(p),task_index=int(f["task_index"]),
                                         start=tick,native_controls=n,corrective_controls=n-tick))
                if arm=="carry":
                    seen[key]=dict(early=int(f["early"]),late=int(f["late"]),native_controls=n,task_index=int(f["task_index"]))
    verified=dict(actor_sha=design["actor_sha256"],native_protocol=digest(native/"protocol.json"),source=rows,source_cases=len(rows),selected=selected,
                  returns=returns,availability=seen,successful_but_no_intervention=unavailable)
    output.mkdir(parents=True,exist_ok=True)
    tmp=output/"source_manifest.partial";tmp.write_text(json.dumps(verified,indent=2));tmp.replace(output/"source_manifest.json")
    (output/"source_files.txt").write_text("\n".join(x["filename"] for x in selected)+"\n")
    print(len(selected),"successful correction suffixes on",len({r["id"]for r in selected}),"source cases",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("native",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();build(a.native,a.output)
