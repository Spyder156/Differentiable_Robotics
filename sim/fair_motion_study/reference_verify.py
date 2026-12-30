"""Reconstruct each executed action and check paired sensor prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(root):
    protocol=json.loads((root/"protocol.json").read_text())
    cases={case["id"]:case for split in ("final","stress") for case in protocol[split]["cases"]}
    rows={}
    counts={}
    timing={}
    for case_id in cases:
        for draw in (11,22):
            for interval in (8,10):
                path=root/"trials"/f"{case_id}_fixed{interval}_draw{draw}.npz"
                if not path.exists():
                    continue
                with np.load(path) as d:
                    n=int(d["steps"])
                    starts=np.arange(0,n,interval)
                    assert np.array_equal(d["starts"],starts)
                    assert np.array_equal(d["action"],d["plans"][np.arange(n)//interval,np.arange(n)%interval])
                    key=f"{draw}/fixed{interval}"
                    rows.setdefault(case_id,{})[key]=dict(goal=int(d["success"]),steps=n,calls=len(starts),
                        reset=d["initial"].tolist(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    timing[case_id,key]=(d["action"][:23],d["signatures"][:24])
                    split="stress" if cases[case_id]["dy"] else "final"
                    panel=counts.setdefault(f"{split}/{key}",dict(n=0,goals=0,steps=0,calls=0))
                    panel["n"]+=1;panel["goals"]+=int(d["success"])
                    panel["steps"]+=n;panel["calls"]+=len(starts)
    checked={"nominal_clock_pairs":0,"nominal_exact_prefix":0,"stress_pairs":0,"stress_exact_prefix":0}
    for case_id,arms in rows.items():
        assert len({tuple(row["reset"]) for row in arms.values()})==1,case_id
        for draw in (11,22):
            fixed8,fixed10=f"{draw}/fixed8",f"{draw}/fixed10"
            if fixed8 in arms and fixed10 in arms:
                if not cases[case_id]["dy"]:
                    checked["nominal_clock_pairs"]+=1
                    a,s=timing[case_id,fixed8];b,t=timing[case_id,fixed10]
                    checked["nominal_exact_prefix"]+=int(np.array_equal(a[:8],b[:8]) and np.array_equal(s[:9],t[:9]))
            if cases[case_id]["dy"]:
                nom=case_id.rsplit("_",1)[0]+"_nominal"
                for key in (fixed8,fixed10):
                    if key in arms and key in rows.get(nom,{}):
                        checked["stress_pairs"]+=1
                        a,s=timing[case_id,key];b,t=timing[nom,key]
                        checked["stress_exact_prefix"]+=int(np.array_equal(a[:23],b[:23]) and np.array_equal(s[:23],t[:23]))
    result=dict(completed=sum(len(v) for v in rows.values()),expected=len(cases)*4,
                panels=counts,prefixes=checked,rows=rows)
    temp=root/"reference_scores.part"
    temp.write_text(json.dumps(result,indent=2)+"\n")
    temp.replace(root/"reference_scores.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    out=verify(p.parse_args().root);print(out["completed"],out["expected"],out["prefixes"])

