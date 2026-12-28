"""Prespecify and seal the fixed-cadence motor comparison before native outcome collection."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np


ARMS = ("ordered", "static")
SEEDS = (11, 22, 33)
MOTOR_FILES = ("design.py", "train_motor.py", "deploy_motor.py", "score_motor.py")
COMMON_FILES = ("actor.py", "data.py", "fit.py", "register.py", "native.py", "compare.py", "sensor.py", "measure.py", "prefixes.py", "vector.py")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1<<20), b""): h.update(b)
    return h.hexdigest()


def atomic(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)


def sealed(path, data):
    if path.exists():
        assert json.loads(path.read_text()) == data, path
    else: atomic(path,data)


def sources(root):
    return {**{f"motor/{f}":sha(root/"motor"/f) for f in MOTOR_FILES},
            **{f"actor_runtime/{f}":sha(root/"actor_runtime"/f) for f in COMMON_FILES}}


def register(root):
    cases=[dict(suite=s,task=t,init=i,exposure="unseen" if s=="10" else "familiar")
           for s in ("spatial","object","goal","10") for t in range(10) for i in (14,31)]
    plan=dict(arms=list(ARMS),seeds=list(SEEDS),cases=cases,steps=18000,batch=80,validate=[4500,9000,13500,18000],
        history=12,proposal=20,applied=10,primary="ordered minus static native whole-task success on familiar tasks; secondary LIBERO-10 compositions, measured named grasp and 25-mm held lift",
        exposure="Same DINO initialization and robot-image exposure, newly fitted visual lineage supplied by the encoder study. Two independent source-only region PCA systems each provide 17x32. All ACT training uses only the familiar training split; validation uses familiar action error. Cases use benchmark init IDs. Repeated init14 has historical evaluations under other cameras, so these are prospectively fixed new policy trajectories, not globally unseen benchmarks or scene IDs.",
        model="Same causal 12-frame ACT, instruction, measured pose and fingers, integer control indices and previous actual action. Zero posterior latent at deployment, twenty ordered native commands predicted, ten executed per call.",
        objective="Whole ordered standardized command L1 + 0.12 future measured-pose L1 + 0.025 latent KL. AdamW lr0.00035→0.00018 after 12k, weight_decay0.0003, norm clip3. Select minimum familiar validation command L1 at four prespecified updates.",
        parity="Source per-camera sensor_pairs, FP16 feature storage, online eight-padded BF16 exterior camera. Native diagnostics and entire applied-command traces accessed after the episode. All outcomes and deviations retained.",
        source=sources(root))
    p=root/"motor_protocol.json"
    if not p.exists():
        assert not any((root/a/"native").is_dir() and any((root/a/"native").glob("*.npz")) for a in ARMS)
    sealed(p,plan)
    return plan


def shared_input(root,arm):
    base=root/arm; dest=base/"motor_source.json"
    if dest.exists():return json.loads(dest.read_text())
    assert (base/"features.ready").exists()
    design=json.loads((base/"data/design.json").read_text())["splits"]
    source={}
    for split in ("train","validation"):
        feats=hashlib.sha256();labels=hashlib.sha256();ticks=0
        for row in design[split]:
            p=base/"data/episodes"/row["file"]
            with np.load(p) as f:
                z,q,a=f["inertia"],f["q"],f["a"]
                assert z.dtype==np.float16 and z.shape==(len(a),17,32) and q.shape==(len(a),8) and a.shape==(len(q),7)
                identity=(row["file"]+"|"+str(row["task"])+"|"+str(row["id"])+"\n").encode()
                feats.update(identity);feats.update(z.tobytes());labels.update(identity);labels.update(q.astype("<f4").tobytes());labels.update(a.astype("<f4").tobytes());ticks+=len(a)
        source[split]=dict(episodes=len(design[split]),ticks=ticks,visual=feats.hexdigest(),ordered_labels=labels.hexdigest())
    assert source["train"]["episodes"]==1183 and source["validation"]["episodes"]==131
    data=dict(arm=arm,source=source,encoder=sha(root/"weights"/(arm+".pt")),projections=sha(base/"data/projections.npz"),design=sha(base/"data/design.json"),clip=sha(base/"inputs/text_clip.npz"),protocol=sha(root/"motor_protocol.json"))
    peer=root/(ARMS[1] if arm==ARMS[0] else ARMS[0])/"motor_source.json"
    if peer.exists():
        other=json.loads(peer.read_text())
        assert data["design"]==other["design"] and data["clip"]==other["clip"]
        for split in source:assert other["source"][split]["ordered_labels"]==source[split]["ordered_labels"]
    sealed(dest,data);return data


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args()
    register(a.root)
