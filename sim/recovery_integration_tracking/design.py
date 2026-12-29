"""Prepare source-only motion calibration and seal a separate held-out feedback test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def make(native, archived, dest):
    doc = json.loads((native / "protocol.json").read_text())
    templates = {r["task_name"]:r for r in doc["rows"] if r["mode"]=="nominal"}
    source_names = sorted({r["task_name"] for r in doc["rows"] if r["split"]=="source"})
    dest.mkdir(exist_ok=True, parents=True)
    packed = {k:[] for k in ("memory","observed","plan","v0","layout","task")}
    receipts = {}
    for task in source_names:
        meta = templates[task]["meta"]
        for layout in (14,32):
            p = archived / f"{meta['suite']}_t{meta['task']:02d}_i{layout:02d}_bidi_11.npz"
            receipts[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(p) as f:
                q, launches, mem, plan = (f[k] for k in ("q","launch","memory","proposal"))
            for j,t in enumerate(launches):
                if t==0 or t+10>len(q):
                    continue
                packed["memory"].append(mem[j])
                packed["observed"].append(q[t:t+10,:3] - q[t,:3])
                packed["plan"].append(plan[j,:10,:3])
                packed["v0"].append(q[t,:3]-q[t-1,:3])
                packed["layout"].append(layout)
                packed["task"].append(task)
    np.savez_compressed(dest/"source_windows.npz", **packed)
    rows = []
    for layout in (22,45):
        for name,template in sorted(templates.items()):
            for mode in ("nominal","slip"):
                prefix = f"self-path/{name}/{layout}"
                rows.append(dict(template, init=layout, mode=mode, id=f"{name}_i{layout}_{mode}",
                                 seed=int(hashlib.sha256(prefix.encode()).hexdigest()[:8],16)))
    assert len(rows)==36
    spec = dict(source=receipts, rows=rows, checkpoint=doc["actor_sha256"],
         methods=["base","predicted_feedback","live_feedback"],
         treatment="At each ten-command ACT launch, preserve all twenty native proposed controls and its auxiliary ordered XYZ displacement prediction. At each execution tick compare the predicted path to measured displacement since issuance. Add the error to the motor's translation setpoint using the simulator's 50-mm per normalized unit, bounded by the controller's existing command limits. The plan's orientation, jaw commands and number of launches remain identical on common histories. The feedforward control uses only motion expected from the issued plan and pre-issue velocity. It receives no within-chunk pose in the correction. Only naturally available sensors are used; no named target, source trajectory or supplied retry.",
         training="Choose a single global time conversion from 0.5..1.0 demo slots per native tick, plus a single fitted nonnegative displacement multiplier. Fit a source motion predictor for the blind comparator. Fit on layout 14, validate stated displacement metrics on 32, freeze before native tests, without evaluating source success.",
         primary="Paired native terminal success. Report nominal and hidden postgrasp disturbances separately. All arms share real physical initial conditions. Fixed cadence isolates corrective content inside a chunk. Nine instructions; two held-out layouts; one frozen policy fit.",
         initial_motion="The pose auxiliary predicts q[t+k] - q[t] in each demo window. Our execution centers its output at the model's predicted k=0 and interpolates over slot k. At issuance all policies execute exactly the same first command.")
    (dest/"protocol.json").write_text(json.dumps(spec,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("native","archived","dest"): p.add_argument(name,type=Path)
    a=p.parse_args()
    make(a.native,a.archived,a.dest)
