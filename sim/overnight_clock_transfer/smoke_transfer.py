"""Confirm the fixed clock reproduces a known ACT before deploying the held-out clocks."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

from native import read_actor
from transfer_design import BASE,SEEDS,atomic
from transfer_fit import FrozenClock
from transfer_native import ClockControl


@torch.inference_mode()
def run(root):
    torch.set_float32_matmul_precision("highest")
    with np.load(BASE/"inputs/text_clip.npz") as f:lang=(f["tokens"]*f["mask"][:,:,None]).sum(1)/f["mask"].sum(1)[:,None]
    checks={}
    for seed in SEEDS:
        actor=read_actor(BASE/"strong_source"/f"bidi_{seed}.pt")
        target=next(iter(sorted((BASE/"strong_native"/f"stock_{seed}_stock").glob("spatial_t00_*.npz"))))
        with np.load(target) as a:
            c={k:a[k].item() for k in ("suite","task","init")};g=torch.tensor(lang[int(a["task_index"])],device="cuda",dtype=torch.float32)
            fixed=ClockControl(actor,g,c,seed,"fixed",None,None)
            commands=np.stack([fixed.step(z,q,t)[0] for t,(z,q) in enumerate(zip(a["z"],a["q"]))])
            difference=abs(commands-a["a"]);max_abs=float(difference.max())
            assert max_abs<1e-4 and np.array_equal(commands[:,-1],a["a"][:,-1]),(seed,max_abs)
            checks[str(seed)]={"source":target.name,"controls":len(commands),"exact":bool(np.array_equal(commands,a["a"])),"maximum_difference":max_abs}
            for rule in ("turn","direct"):
                ck=torch.load(root/"models"/f"{rule}_1_{seed}.pt",map_location="cuda",weights_only=True)
                net=FrozenClock(rule).eval().cuda();net.load_state_dict(ck["state"])
                ctl=ClockControl(actor,g,c,seed,rule,net,ck)
                for t,(z,q) in enumerate(zip(a["z"][:40],a["q"][:40])):ctl.step(z,q,t)
                assert np.isfinite(ctl.scores).all() and sum(ctl.choices)==2
                checks[str(seed)][rule]=dict(decision_ticks=ctl.times,conditional_probability=ctl.scores,selected=ctl.choices)
    atomic(root/"frozen_motor_parity.json",checks);print(checks,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
