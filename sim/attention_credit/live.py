"""Apply the source-frozen terminal-return ensemble on nine genuinely observed stereo pairs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from mixer import ReturnMixer,camera_tokens

BRANCHES=("extra_pass","refresh")

class CreditSelector:
    def __init__(self,refiner,folder,method):
        self.refiner=refiner;self.method=method
        folder=Path(folder);receipt=json.loads((folder/"training.json").read_text())
        self.prices=dict(zip(BRANCHES,receipt["thresholds"][method]["0.25"]))
        self.nets=[]
        for seed in (11,22,33):
            name=f"{method}_{seed}";p=folder/"fit"/(name+".pt")
            if hashlib.sha256(p.read_bytes()).hexdigest()!=receipt["models"][name]["sha256"]:raise ValueError(p)
            net=ReturnMixer(refiner,method.endswith("turn")).to(refiner.rm.device).eval()
            net.load_state_dict(torch.load(p,map_location=refiner.rm.device,weights_only=True));self.nets.append(net)

    @torch.inference_mode()
    def score9(self,refiner,rgb9,q9,previous9,robot,held):
        if refiner is not self.refiner or refiner.goal_index is None:raise ValueError("Set the current native goal before inference")
        device=refiner.rm.device
        rgb=torch.as_tensor(np.asarray(rgb9)[::2],device=device)[None]
        sensors=torch.as_tensor(np.concatenate([np.asarray(q9)[::2],np.asarray(previous9)[::2]],axis=-1),device=device,dtype=torch.float32)[None]
        aux=torch.as_tensor(np.r_[robot,np.asarray(held).ravel()],device=device,dtype=torch.float32)[None]
        physical=camera_tokens(refiner,rgb,refiner.goal_table[refiner.goal_index][None])
        values=torch.stack([net(physical,sensors,aux) for net in self.nets]).mean(0)[0].cpu().tolist()
        return dict(zip(BRANCHES,values))
