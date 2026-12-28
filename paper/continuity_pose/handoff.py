"""Describe what the nominal motor physically retained after the privileged approach finished."""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis import sha


def describe(root):
    summary = json.loads((root/"results.json").read_text())
    rows = []
    for rec in summary["records"]:
        if rec["mode"] != "pose" or rec["group"] == "familiar":
            continue
        cut = rec["onset"] + rec["span"]
        trajectory = root/"native"/(rec["case"]+"_pose.npz")
        with np.load(trajectory) as f:
            target = int(f["terminals"][0])
            grasp = f["grasp"][:, target]
            lifted = grasp & (f["rise"][:, target] >= .025)
            after = np.flatnonzero(lifted[cut:])
            openings = np.flatnonzero(f["applied"][cut:, 6] < 0)
            at = min(cut, len(grasp)-1)
            rows.append(dict(case=rec["case"], target=rec["target"], handoff_tick=cut,
                             held_lift_at_handoff=bool(lifted[at]), terminal_grasp=bool(grasp[-1]),
                             last_held_lift_after_handoff=int(after[-1]) if len(after) else None,
                             first_open_command_after_handoff=int(openings[0]) if len(openings) else None,
                             placement=rec["place"], native_sha256=sha(trajectory)))
    (root/"handoff.json").write_text(json.dumps(dict(results_sha256=sha(root/"results.json"), rows=rows),indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    describe(p.parse_args().root)
