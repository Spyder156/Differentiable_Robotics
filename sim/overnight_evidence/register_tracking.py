"""Seal new physical starts and a pose-free visual reacquisition follow-up after calibration feedback."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def main(h):
    r=h/"overnight_physics/evidence"
    dest=r/"tracking"
    dest.mkdir(exist_ok=True)
    base=json.loads((r/"protocol.json").read_text());recover=json.loads((r/"recovery/protocol.json").read_text())
    source={v["key"]:v for v in base["sources"]}
    groups=[];supervision={}
    for task,t in recover["tasks"].items():
        origin=source[t["source_case"]]["origin"]
        if not t["heldout"]:
            with np.load(h/"continuity_acquisition/result"/(origin+"__normal.npz")) as ref:
                index=ref["objects"].tolist().index(t["object"]);supervision[task]=ref["pos"][0,index,:2].tolist()
        splitmap={"test":[43,45]}
        if not t["heldout"]:splitmap.update(train=[0,2,4,6,8,10,12,16,19,20,22,24],validation=[1,5,11,15])
        for split,initial in splitmap.items():
            for init in initial:
                group=f"{task}_i{init:02d}"
                seed=int(hashlib.sha256(("acquisition-tracker/"+group).encode()).hexdigest()[:8],16)
                for m in base["modes"]:
                    groups.append(dict(id=group+"_"+m,group=group,task_name=task,case=t["source_case"],target_idx=t["target_idx"],init=init,mode=m,seed=seed,split=split,heldout=t["heldout"]))
    doc=dict(
        motivation="Exploratory follow-up triggered by a calibration-only example. Re-localizing an object from one post-opening view can select an obstacle when the gripper occludes the target. Existing four primary branches and fit protocol stay independently registered.",
        question="Does remembering earlier causal views improve the ability to act on an identical learned failure signal, independently of camera-only recognition quality?",
        source_supervision="Only the six source tasks expose physical named-object XY relative to their annotated demonstration's initial true XY, after eight native open-retreat actions. All three held-out tasks omit any source/test object coordinates from policy files. Initial source RGB mask, grasp wrist height, intrinsics/extrinsics and demonstration trajectory remain available on all nine instructions.",
        estimator="Softmax mixture of reset, just-before-retry, and freshly reopened external-RGB template estimates. Inputs visual discrepancy, each matcher cost/scale, measured wrist/finger state. Train by source displacement loss in XY; tune size, epoch and regularization on separate native calibration initializations. No test-based fitted selection. One source-fit head shared across object families. Never reads native object poses, labels, mode, task name or index.",
        actions=["carry","current","initial","bounded","learned"],
        bounded="Use freshly re-observed offset if its horizontal distance from reset estimate is at most 35 mm, else use reset estimate.",
        opportunities="Fixed source lift+6, eight open/retreat commands, then exactly the original 24-control approach and same reference+feedback motor. All retry arms spend one replan opportunity. The test also recombines already sealed recognition/cost thresholds with each physically executed retry. A separately online recognition+learned-recovery rollout will run on one fresh init and the nominal/far/slip subset.",
        main_endpoints="Native task success, any genuine sustained ≥25mm named lift after retry, target placement, paired task-cluster intervals, actual intervention costs/harms. Keep all modes including nulls. Compare reset-only/current-only/35mm bound/learned, and differential gain under the same frozen outcome-aware gate versus equal-call allocation. Source/disjoint layout validations additionally measure localization mm.",
        counts={k:sum(x["split"]==k for x in groups) for k in ("train","validation","test")},test_initializations=[43,45],tasks=recover["tasks"])
    (dest/"protocol.json").write_text(json.dumps(doc,indent=2)+"\n")
    (dest/"manifest.jsonl").write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in groups))
    (dest/"training_only_origins.json").write_text(json.dumps(supervision,indent=2)+"\n")
    print(doc["counts"])

if __name__=="__main__":main(Path(sys.argv[1]))
