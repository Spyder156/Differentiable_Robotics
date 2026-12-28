"""Apply the same frozen camera, smooth coordinate chart and regional projection online."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from chart import Chart
from native import Camera


class RegionalCamera(Camera):
    def __init__(self,root,kind):
        assert kind=="v1c"
        super().__init__(root/"inputs",Path(os.environ["INERTIA_V1C"]))
        self.chart=Chart.load(root/"chart.pt","cuda")
        calibration=root.parent/"calibration.json"
        self.padding=json.loads(calibration.read_text())["padding"] if calibration.is_file() else 8
        with np.load(root/"data/projections.npz") as f:
            self.p=[torch.tensor(f[k+str(j)],device="cuda") for j in (2,3) for k in ("mu","basis")]

    @torch.inference_mode()
    def encode(self,frames,prec="bf16"):
        assert prec=="bf16"
        imgs=[np.asarray(Image.fromarray(f).resize((224,224),Image.Resampling.BICUBIC)) for f in frames]
        n=len(imgs);imgs+=[imgs[-1]]*(self.padding-n)
        x=torch.from_numpy(np.stack(imgs)).permute(0,3,1,2).contiguous().cuda().float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=self.net((x-self.mean)/self.dev)
        h=self.chart(z.half().float()).half().float()
        m0,b0,m1,b1=self.p
        compact=torch.cat([((h[:,:256]-m0)@b0)[:,None],(h[:,256:].reshape(-1,16,128)-m1)@b1],1)
        return compact[:n].flatten(1).half().cpu().numpy()
