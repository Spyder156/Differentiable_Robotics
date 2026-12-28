"""Compare every actually applied action and measured state in the strict causal negative control."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(root):
    design=json.loads((root/"protocol.json").read_text())
    results=[]
    for seed in design["seeds"]:
        for case in design["cases"]:
            prefix=f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}"
            paths=[root/"native"/f"{prefix}_causal_{mode}_{seed}.npz" for mode in ("revised","prefix_only")]
            with np.load(paths[0]) as a,np.load(paths[1]) as b:
                keys=("start","a","q","img","z","proposal","end","success","finger","grasp","rise","clauses")
                checks={k:bool(np.array_equal(a[k],b[k])) for k in keys}
                results.append(dict(**case,seed=seed,ticks=len(a["a"]),launches=len(a["launch"]),exact=checks))
    fields={k:sum(r["exact"][k] for r in results) for k in results[0]["exact"]}
    out=dict(trials=len(results),ticks=sum(r["ticks"]for r in results),planning_calls=sum(r["launches"]for r in results),
             exact_trials_by_field=fields,rows=results,
             comparator="Same trained triangular actor, normal observed-window readout versus history-prefix readout. Each receives identically measured inputs through the first command disagreement; the arrays above compare through native termination.")
    (root/"negative_control_exact.json").write_text(json.dumps(out,indent=2))
    print(out["trials"],out["ticks"],out["planning_calls"],fields)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);a=p.parse_args()
    audit(a.study)
