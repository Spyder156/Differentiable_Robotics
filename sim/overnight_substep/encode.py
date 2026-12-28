"""Evaluate identical substep images using released DINO and the two matched cameras."""
import json
import sys
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def run(root):
    sys.path.insert(0,str(root.parent/"inputs"))
    from grasp_state import Features
    torch.set_float32_matmul_precision("highest")
    mu=torch.tensor([.485,.456,.406],device="cuda").view(1,3,1,1)
    sd=torch.tensor([.229,.224,.225],device="cuda").view(1,3,1,1)
    cases=json.loads((root/"protocol.json").read_text())["cases"]
    for arm in ("dino","ordered","static"):
        out=root/"features"/arm;out.mkdir(exist_ok=True,parents=True)
        net=Features() if arm=="dino" else Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json")
        net=net.eval().cuda()
        for case in cases:
            path=out/(case["id"]+".npz")
            if path.exists():continue
            with np.load(root/"capture"/path.name) as f:rgb=f["rgb"]
            vals={"fp32":[],"bf16":[]}
            for start in range(0,len(rgb),8):
                block=rgb[start:start+8];n=len(block);pad=np.concatenate([block,np.repeat(block[-1:],8-n,axis=0)])
                x=torch.tensor(pad,device="cuda").permute(0,3,1,2).contiguous().float()/255
                x=(x-mu)/sd
                for key in vals:
                    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=key=="bf16"):
                        z=net(x)[:n]
                    vals[key].append((z.float() if key=="fp32" else z.half()).cpu().numpy())
            with path.with_suffix(".part").open("wb") as f:np.savez_compressed(f,**{k:np.concatenate(v) for k,v in vals.items()})
            path.with_suffix(".part").replace(path)
            print(arm,case["id"],len(rgb),flush=True)
        del net;torch.cuda.empty_cache()
    (root/"encoding.complete").write_text("Three camera objectives at two numerical precisions.\n")


if __name__=="__main__":run(Path(sys.argv[1]))
