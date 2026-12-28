"""Fix one successful same-instruction demonstration, source checks and new starts before inference."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def run(base):
    archive=base/"continuity_acquisition/result"
    previous=json.loads((base/"continuity_pose/protocol.json").read_text())
    cases=[]
    for c in previous["cohort"]:
        good=[]
        for p in sorted(archive.glob("*__normal.npz")):
            with np.load(p) as f:
                if str(f["suite"])!=c["suite"] or int(f["task"])!=c["task"] or not f["goal"]:continue
                tg=f["objects"].tolist().index(c["target"])
                if (f["grasp"][:,tg]&(f["rise"][:,tg]>=.025)).any():good.append(p.stem.split("__")[0])
        if good:
            cases.append(dict(suite=c["suite"],task=c["task"],group=c["group"],instruction=c["instruction"],target=c["target"],source=good[0]))
    assert len(cases)==9
    root=base/"continuity_reference";root.mkdir(exist_ok=True)
    spec=dict(cases=cases,validation_inits=[6,31],test_inits=[23,46],variants=["parent","replay","unshifted","visual"],n=72,
        protocol="One previously successful, same-instruction demonstrated trajectory per eligible task. Training-free selector fixed before scoring. Eighty-one percent or other success thresholds are not used. On the source reference only, a named-object silhouette in the initial image and the grasp/held-lift phase are provided as annotations. Online visual retargeting uses the initial ordinary exterior RGB only, original camera calibration, and measured robot state. One source masked RGB/edge appearance patch with translations plus small scale changes, bounded displacement, converts pixel motion to XY translation in fixed workspace. Smoothly add the translation in the reference grasp/release interval. Wrist orientation and gripper timing are the source trajectory; no true test object poses, depth, online visual masks, predicates or target timing are available. Exact replay, zero-displacement proprio feedback, visual-displacement feedback, and usual causal ACT. Same source length, same ACT plan every ten steps, physical goal/timeout. Native predicates/target pose collected after each trial only for evaluation. All qualifying previous pose tasks with a successful matching instruction reference are included. Two LIBERO-90 tasks lack eligible same-instruction sources. Conditional imitation evaluation; the reference discloses how to perform each held-out instruction.")
    (root/"protocol.json").write_text(json.dumps(spec,indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("archive",type=Path);run(a.parse_args().archive)
