"""Build the source roster from the archived demonstration timestamps."""
import argparse
import json
from pathlib import Path
import numpy as np

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("calibration",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    tasks=json.loads(Path(__file__).with_name("protocol.json").read_text())["source_ids"]
    rows=[]
    for f in sorted(a.calibration.glob("*.npz")):
        split,task,episode=f.stem.split("_")
        if int(task) in tasks:
            with np.load(f) as z:rows.append(dict(name=f.name,task=int(task),episode=int(episode),ticks=z["ticks"].tolist()))
    assert len(rows)==249
    a.out.write_text(json.dumps(rows))
