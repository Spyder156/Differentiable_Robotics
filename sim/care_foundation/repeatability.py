"""Measure same-draw test/retest variability for the two independent fixed5 executions."""
import json
from pathlib import Path
import sys
import numpy as np

root=Path(sys.argv[1])
rows=[]
for path in sorted((root/"outputs/test/fixed5").glob("*.npz")):
    with np.load(path) as anchor,np.load(root/"allocation/test/fixed5"/path.name) as replication:
        n=min(len(anchor["actions"]),len(replication["actions"]))
        diff=np.flatnonzero((anchor["actions"][:n]!=replication["actions"][:n]).any(1))
        t=int(diff[0]) if len(diff) else None
        rows.append(dict(case=path.name,initial_match=bool(np.array_equal(anchor["initial"],replication["initial"])),
                         identical_actions=(t is None and len(anchor["actions"])==len(replication["actions"])),
                         first_difference=t,first_max_abs=float(abs(anchor["actions"][t]-replication["actions"][t]).max()) if t is not None else None,
                         reference=int(anchor["success"]),allocation=int(replication["success"])))
assert len(rows)==120
r=dict(n=len(rows),initial_match=sum(x["initial_match"] for x in rows),identical_actions=sum(x["identical_actions"] for x in rows),
       identical_outcomes=sum(x["reference"]==x["allocation"] for x in rows),rows=rows)
(root/"fixed5_repeatability.json").write_text(json.dumps(r,indent=2))
