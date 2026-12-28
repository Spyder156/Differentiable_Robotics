"""Select the source-shape route on archived pixels before either new motor is deployed."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from design import atomic,sha


@torch.inference_mode()
def run(root):
    sys.path.insert(0,str(root/"inputs"))
    from grasp_state import Features
    src=root/"source";weight=src/"weights/static.pt"
    net=Features(weight,root/"inputs/dinov2_base_config.json").cuda().eval()
    with np.load(src/"static/sensor_pairs.npz") as f:rgb=f["rgb"];ids=f["episode_tick"]
    lookup={e["ep"]:e["start"] for e in json.loads((src/"index.json").read_text())};ind=[lookup[int(i)]+int(t) for i,t in ids]
    expected=np.load(src/"cache/static.npy",mmap_mode="r")[ind]
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(arr,size):
        v=[np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in arr]
        n=len(v);v+=[v[-1]]*(size-n)
        x=torch.tensor(np.stack(v),device="cuda").permute(0,3,1,2).contiguous().float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16):z=net((x-mu)/sd)
        return z[:n].half().cpu().numpy()
    comparisons={}
    for size in (8,64):
        z=np.concatenate([encode(rgb[i:i+8],size) for i in range(0,len(rgb),8)])
        singles=np.stack([encode([v],size)[0] for v in rgb])
        err=np.abs(z.astype("f")-expected.astype("f"))
        comparisons[size]=dict(fraction_identical=float((err==0).mean()),maximum_absolute_difference=float(err.max()),
                               paired_batch_peers_equal=bool(np.array_equal(z,singles)))
    assert comparisons[64]["fraction_identical"]>.99999 and comparisons[64]["paired_batch_peers_equal"],comparisons
    atomic(root/"calibration.json",dict(padding=64,measurements=comparisons,photo_count=len(rgb),source=sha(src/"static/sensor_pairs.npz"),
        encoder=sha(weight),route="FP32 image normalization, BF16 static backbone and heads, raw FP16 storage, then a FP32 chart, FP16 chart storage, FP32 regional projection, compact FP16 storage. All operations remain padded to 64 through projection. Active frames are sliced last."))
    print(comparisons,flush=True)


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest");run(Path(sys.argv[1]))
