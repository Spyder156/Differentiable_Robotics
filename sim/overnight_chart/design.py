"""Prespecify a constrained camera chart, its flexible control and matched policy comparisons."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ARMS=("bounded","wide")
SEEDS=(11,22,33)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()


def atomic(path,data):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+f".{os.getpid()}.part")
    t.write_text(json.dumps(data,indent=2));t.replace(p)


def sealed(path,data):
    if path.exists():assert json.loads(path.read_text())==data,path
    else:atomic(path,data)


def register(root):
    cases=[dict(suite=s,task=t,init=i,exposure="unseen" if s=="10" else "familiar")
           for s in ("spatial","object","goal","10") for t in range(10) for i in (14,31)]
    code={k:sha(root/k) for k in ("code/chart.py","code/train_chart.py","code/export.py","code/sensor.py","code/design.py",
        "motor/train_motor.py","motor/deploy_motor.py","actor_runtime/actor.py","actor_runtime/compare.py","actor_runtime/fit.py")}
    plan=dict(arms=list(ARMS),seeds=list(SEEDS),cases=cases,steps=18000,batch=80,validate=[4500,9000,13500,18000],code=code,
        motivation="Follow-up after observing 6.67 vs 22.36 effective displacement rank in the ordered vs static camera. No native motor outcomes from either new chart were available at registration.",
        camera="Same frozen 2304-coordinate static-loss exterior camera for both variants. Three successive invertible maps for its 256-coordinate class token; another shared triple on each of its sixteen 128-coordinate cells. Each block rotates coordinates, applies smooth monotone scalar functions and rotates back. Between any two input vectors, the chart can change Euclidean distance by at most a factor of two (bounded) or 64 (wide) in either direction. This is a statement about the real-valued map before regional projection and numerical storage.",
        chart_fit="4096 steps, batch 48, identical initial identity, random triplets with strides 1,2,4 from the 1183 motor-training episodes. Predict within-episode measured hand translation, relative SO(3) rotation and aperture change. Full vector turning and the ratio of consecutive speeds are matched to those measured changes with continuous motion weighting. Choose among four source-validation checkpoints. No object states or episode-pair labels are supplied.",
        motor="Same 18k causal ACT fit and selected-checkpoint rule as the matched-camera study. Predict twenty ordered controls and execute ten. Each chart fits its own 32-coordinate regional projection using the same source-only procedure.",
        primary="Compare bounded versus wide on 180 familiar whole-task rollouts. Compare against the unmodified static camera from the matched study on its same 180 native starts, retaining camera and reset discrepancies. Independently report 60 long-task runs per arm. The earlier camera rank motivated these exploratory new models.",
        calibration="Choose a single source-calibrated backbone batch shape on sixteen archived source RGBs for both policies, before new motor outcomes. The original matched static policy is a separate cross-worker comparison.",
        projection="Full width for camera geometry; ACT receives class and regional PCA like its static control.",
        source_design=sha(root/"inputs/design.json"))
    sealed(root/"motor_protocol.json",plan);return plan


def shared_input(root,arm):
    base=root/arm;path=base/"motor_source.json";export=json.loads((base/"export.json").read_text())
    assert sha(base/"chart.pt")==export["chart"]
    if path.exists():return json.loads(path.read_text())
    episodes=json.loads((base/"data/design.json").read_text())["splits"];source={}
    for split in ("train","validation"):
        feature=hashlib.sha256();label=hashlib.sha256();ticks=0
        for row in episodes[split]:
            with np.load(base/"data/episodes"/row["file"]) as f:
                z,q,a=f["inertia"],f["q"],f["a"]
            identity=(row["file"]+"|"+str(row["task"])+"|"+str(row["id"])+"\n").encode()
            feature.update(identity);feature.update(z.tobytes());label.update(identity);label.update(q.astype("<f4").tobytes());label.update(a.astype("<f4").tobytes());ticks+=len(q)
        source[split]=dict(episodes=len(episodes[split]),ticks=ticks,ordered_labels=label.hexdigest(),visual=feature.hexdigest())
    result=dict(arm=arm,source=source,chart=export["chart"],encoder=sha(root/"weights"/(arm+".pt")),design=sha(base/"data/design.json"),
        projections=sha(base/"data/projections.npz"),protocol=sha(root/"motor_protocol.json"))
    sealed(path,result);return result
