"""Lock a stratified motor-tape sample before observing camera geometry."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select(root):
    dest=root/"encoder_ablation/substep";(dest/"source").mkdir(exist_ok=True,parents=True)
    cases=[]
    for suite,task in itertools.product(("spatial","object","goal","10"),(0,5)):
        paths=sorted((root/"joint/strong_native/stock_11_stock").glob(f"{suite}_t{task:02}_i*.npz"))
        assert len(paths)==2
        for path in paths:
            with np.load(path,allow_pickle=False) as a:
                cmds=a["a"];n=len(cmds)
                # One early reach, a later fixed interval, and the first command-sign change or mid-episode.
                switch=np.flatnonzero(np.sign(cmds[1:,-1])!=np.sign(cmds[:-1,-1]))+1
                onsets=[min(6,n-6),min(32,n-6),max(0,min(int(switch[0] if len(switch) else n//2)-2,n-6))]
                target=dest/"source"/path.name
                np.savez_compressed(target,a=cmds[:max(onsets)+6],q=a["q"][:max(onsets)+6],entry=a["start"],img=a["img"][:max(onsets)+6])
                cases.append(dict(id=path.stem,suite=suite,task=task,init=int(a["init"]),instruction=str(a["task_name"]),
                    onsets=onsets,source_sha=sha(path),tape_sha=sha(target)))
    d=dict(cases=cases,motor="Stock strong ACT, seed 11. Two fixed instruction indices from each suite and both rostered scene starts.",
        native="Replay the original commands, hook the existing solver without changing its step size. Compare against an independently reset uninstrumented replica.",
        geometry="Compare incoming and outgoing unit displacements separated by 1, 2, 4 and 8 solver steps. Use identical center times. Primary subset requires measured hand speed above 40 mm/s both ways and measured hand turn below ten degrees at every interval. Report the unfiltered sample separately. Ignore zero feature displacements when defining direction; record their number.",
        methods=["released DINOv2-B spatial and class tokens","ordered INERTIA","spatial-and-semantic-only matched INERTIA"],
        precisions=["full fp32","deployed bf16 with fp16 output"],inference="Same bicubic 224 image for every arm at a given instant. No averaging.",
        interpretation="Resolution-dependent stability of finite differences under this renderer and replay. These measurements cannot prove differentiability of a continuous function.")
    dest.joinpath("protocol.json").write_text(json.dumps(d,indent=2))


if __name__=="__main__":select(Path(sys.argv[1]))
