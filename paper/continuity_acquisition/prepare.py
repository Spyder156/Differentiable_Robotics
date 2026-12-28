"""Seal archived trajectories before collecting new passive native telemetry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main(h,out):
    a=h/"dec29_path_actor/transfer";p=h/"full_chunks_dec25/foundation_clock/native"
    out.mkdir(exist_ok=True,parents=True);(out/"inputs").mkdir(exist_ok=True)
    records=[];spec=json.loads((a/"protocol.json").read_text())
    for init in spec["inits"]:
        for task in spec["cohort"]:
            for arm in ("geometry","fixed"):
                name=f"{task['suite']}_{task['task']}_{init}_11_clean_full_{arm}.npz"
                records.append((f"act_{name[:-4]}",a/"test"/name,task["suite"],task["task"],init,arm))
    for task in range(10):
        for init in (14,41):
            name=f"t{task:02}_i{init:02}_fixed8.npz"
            records.append(("pi05_"+name[:-4],p/name,"10",task,init,"pi05"))
    manifest=[]
    for key,path,suite,task,init,arm in records:
        with np.load(path,allow_pickle=False) as f:
            pi=arm=="pi05";u=f["action" if pi else "applied"]
            ticks=f["frame_times" if pi else "frames"]
            rgb=f["rgb"];q=f["q"]
            target=out/"inputs"/(key+".npz")
            kwargs=dict(suite=suite,task=task,init=init,arm=arm,actions=u,states=q,start=str(f["sim_digest" if pi else "start"]),
                        camera=str(f["camera_digest" if pi else "camera"]),ticks=ticks,frames=np.array([digest(x) for x in rgb]),
                        success=bool(f["success"]),pulses=(suite in ("10","90") and arm=="geometry"))
            if not pi:kwargs["clauses"]=f["goal_history"]
            np.savez_compressed(target,**kwargs)
            manifest.append(dict(key=key,source=str(path.relative_to(h)),case=[suite,task,init],arm=arm,controls=len(u),
                                 action_digest=digest(u),state_digest=digest(q),source_sha=hashlib.sha256(path.read_bytes()).hexdigest()))
    protocol=dict(files=manifest,primary="Every clean full geometry and full independent fixed seed 11 ACT on the full 18-instruction paired roster and both sealed initializations. All 20 previously archived pi0.5 fixed8 traces on the ten identical long instruction names, separate initializations.",
                  primary_measures="MuJoCo fingerpad-to-target collision-geometry distance clipped at 25cm; any finger contact; native two-finger named grasp; named grasp concurrent with 25mm height increase; release; non-target and receiver contacts; official goal predicates each tick.",
                  control="For every held-out ACT geometry episode with target movable subjects, force 16 close commands starting two controls before its nearest original measured bilateral approach, or at the midpoint of the logged episode. Preserve all six issued arm coordinates and horizon. Counterfactual uses subsequent normal replay ground truth; diagnostic only. Report tight/relaxed exact parity separately.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print(len(manifest),"registered source files",sum(r["controls"] for r in manifest),"archived nominal commands",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("h",type=Path);ap.add_argument("out",type=Path);a=ap.parse_args();main(a.h,a.out)
