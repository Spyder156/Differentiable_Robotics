"""Replace only the source-masked registration inside exactly the observed retry."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

from component_native import Recovery, simulate


def main(root,part,shard,count):
    spec=json.loads((root/"protocol.json").read_text());rows=spec[part]
    tasks=json.loads((root/"inputs/recovery/protocol.json").read_text())["tasks"]
    sources={r["key"]:r for r in json.loads((root/"inputs/protocol.json").read_text())["sources"]}
    out=root/part;out.mkdir(exist_ok=True)
    if part=="test":
        from correspondence import features, output
        archive=np.load(root/"fits.npz")
    for row in rows[shard::count]:
        key=row["id"]
        with np.load(root/"inputs/recovery/refs"/(row["task_name"]+".npz")) as f:ref=dict(f)
        timing=sources[row["case"]]["targets"][row["target_idx"]]
        for rule in (("zero","annotated") if part=="train" else spec["arms"]):
            p=out/(key+"_"+rule+".npz")
            if p.exists():continue
            class Targeting(Recovery):
                def __init__(self, teacher_ref):
                    # The unmasked methods cannot consult the human/simulator-selected reference mask.
                    safe=teacher_ref if rule=="annotated" else {k:v for k,v in teacher_ref.items() if k!="mask"}
                    super().__init__(safe)
                def action(self,age,image,q):
                    if age==8:
                        if rule=="zero":
                            self.delta=np.zeros(3)
                        if rule not in ("zero","annotated"):
                            X,cost,grid=features(self.r["img"],image,self.r["q"][int(self.r["grasp"]),:3],self.r["K"],self.r["E"])
                            self.delta,weights=output(X,cost,grid,rule,archive)
                            if rule in ("imitation","return_weighted"):
                                np.save(out/(key+"_"+rule+"_weights.npy"),weights)
                        if rule=="annotated" or part=="train":
                            obs=out/(key+"_observation.npz");digest=hashlib.sha256(image.tobytes()).hexdigest()
                            if obs.exists():
                                with np.load(obs) as f:assert str(f["digest"])==digest
                            else:
                                with obs.with_suffix(".partial").open("wb") as f:np.savez_compressed(f,image=image,q=q,digest=digest)
                                obs.with_suffix(".partial").replace(obs)
                    return super().action(age,image,q)
            simulate(row,tasks[row["task_name"]],timing,ref,rule,p,recovery_factory=Targeting)
        print("complete",part,key,flush=True)

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
