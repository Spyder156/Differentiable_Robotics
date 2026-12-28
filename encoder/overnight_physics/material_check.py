"""Independent sensor, surface correspondence and last-block gradient checks on one training sequence."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from material_fit import Examples,single_step
from material_model import VisualTail,Transport
from streams import FrameReader,write
def run(root):
    folder=Path("/tmp/nightcam_panels");m=json.loads((root/"results/material/protocol.json").read_text())
    source=next(r for r in m["rows"] if r["part"]=="train" and (folder/r["key"]/"labels.npz").exists())
    demos=json.loads((root/"results/material/demo_cache.json").read_text())["rows"]
    demo=next(r for r in demos if r["part"]=="train")
    class Thin(Examples):
        def __init__(self):
            self.items={};self.groups={("demo","train"):[demo["key"]],("surface","train"):[source["key"]]}
            self.am=torch.zeros(7,device="cuda");self.ad=torch.ones(7,device="cuda")
            for j,r in enumerate((demo,source)):
                data=np.load(folder/r["key"]/"labels.npz");d={k:data[k] for k in data.files};d["h"]=np.load(folder/r["key"]/"hidden.npy",mmap_mode="r")
                if j:
                    d["index"]={int(t):i for i,t in enumerate(d["ticks"])};d["opt"]={int(t):i+len(d["ticks"]) for i,t in enumerate(d["opt_ticks"])}
                    v=d["valid_backward"];d["delta"]=(d["backward"].astype(float)*v[...,None]).sum(-2)/np.maximum(1,v.sum(-1,keepdims=True));d["weight"]=v.mean(-1);d["motion"]=d["weight"]*(np.linalg.norm(d["delta"],axis=-1)>.35)
                self.items[r["key"]]=d
    ds=Thin();reader=FrameReader(root);view=VisualTail(reader);net=Transport().cuda()
    stats={}
    for arm in ("frozen","fixed_address","image_transport","measured_transport"):
        view.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
        loss,v=single_step(view,net,ds,arm,"train",np.random.default_rng(49),6,True);loss.backward()
        grad=float(sum((p.grad.float().square().sum() for p in view.block.parameters() if p.grad is not None),loss.new_zeros(())).sqrt())
        assert np.isfinite(grad) and ((grad==0)==(arm=="frozen"))
        stats[arm]=dict(loss=float(loss.detach()),gradient=grad,source_moving_px=float(v["moving_reference"]),coverage=float(v["motion_coverage"]))
    write(root/"results/material/check.json",dict(which=source["key"],demo=demo["key"],results=stats))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
