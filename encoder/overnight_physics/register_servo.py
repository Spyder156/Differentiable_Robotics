"""Predeclare the independent native visual-goal cohort and paired metrics."""
import argparse,hashlib,json
from itertools import product
from pathlib import Path
import numpy as np
from streams import write,digest


def register(root):
    spec=json.loads((root/"core/previous_split.json").read_text())
    tasks=set(spec["source_ids"])
    src=[e for e in json.loads((root/"source/compact/design.json").read_text())["splits"]["train"] if e["task"] in tasks]
    src.sort(key=lambda e:e["id"]);rng=np.random.default_rng(739821)
    roster=[(suite,i) for suite in ("spatial","object","goal","10") for i in (0,3,6,9)]
    roster.extend(("90",i) for i in (3,12,21,30,39,48,57,66))
    cmd=np.array([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1],[.18,0,0,0,0,0,-1],[-.18,0,0,0,0,0,-1],
        [0,.18,0,0,0,0,-1],[0,-.18,0,0,0,0,-1],[0,0,.18,0,0,0,-1]],dtype=np.float32)
    cases=[]
    for suite,task in roster:
        for init in (16,41):
            donor=src[int(rng.integers(len(src)))];a=int(rng.choice([2,3]));b=int(rng.choice([4,5]))
            goals=[dict(kind="planar",actions=[a,a,b,b],dt=[4,8,8,4]),
                   dict(kind="reach_close",actions=[b,a,1,1],dt=[8,4,4,8]),
                   dict(kind="lift_open",actions=[a,6,6,0],dt=[4,8,4,8])]
            cases.append(dict(key=f"{suite}_t{task:02}_i{init:02}",suite=suite,task=task,init=init,donor=donor["file"],donor_task=donor["task"],prefix_ticks=int(rng.integers(20,57)),goals=goals))
    plan=dict(cases=cases,commands=cmd.tolist(),test_arms=["original","attention","attention_physical","displacement","observer","hold","replay"],
            primary_seed=11,primary="Mean final sqrt(EEF XYZ squared Euclidean error + 0.25 times squared jaw aperture error) in mm at 24 control ticks. Pair all three goals and two starts within each instruction. Prespecified contrasts of displacement/observer vs original and supervised attention, with conditional percentile bootstrap over the 24 task IDs (10000 draws, seed 58871). No outcome-based exclusions.",
            secondary="EEF/jaw in native mm, combined ≤10mm, variable horizon traces, training-suite vs LIBERO-10/90 partitions, measured runtime, actual commanded switches and learned-arm disagreement at the first common view. Replay uses the known reference commands for physical repeatability only; hold gives the unconditional reference. Additional action-history/clock interventions separately labeled.",
            scoring="Goals use a recorded real terminal exterior image and hidden measured reached hand+finger state. Only the image and timestamps enter the controller. Per calibration, fit a common camera-space ridge that decodes the difference to a goal seen as a singleton, using source native fork images with clean/shifted views. Seven source-calibrated mean motor effects (4 or 8 controls) then choose the branch minimizing predicted 4D residual. Actual simulator state, donor actions beyond the observed prefix, ground-truth goal command, task, physical phase, and hidden success are unavailable to policy. Hold is applied for the remaining controls of its primitive.",
            provenance="Fresh reference histories and goal commands registered before native program evaluation; earlier unrelated precision/servo endpoints on the same benchmark were seen historically. Fingerprint initial and decision reset, camera/state hashes, complete source manifest, and evaluate arm prefixes in identical versions. Any numerical mismatch is reported separately and never silently replaced.")
    dst=root/"results/servo/protocol.json";dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():assert json.loads(dst.read_text())==plan
    else:write(dst,plan)
    return plan
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);register(p.parse_args().root)
