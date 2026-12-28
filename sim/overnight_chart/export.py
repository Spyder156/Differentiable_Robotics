"""Export the learned chart without changing the regional camera or ACT input contract."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from chart import Chart
from design import ARMS,atomic,sha
from export_features import project,projection


@torch.inference_mode()
def export(root,arm):
    src=root/"source";base=root/arm;data=base/"data";(data/"episodes").mkdir(exist_ok=True,parents=True)
    for d in ("models","native","locks","logs"):(base/d).mkdir(exist_ok=True)
    if not (base/"inputs").exists():(base/"inputs").symlink_to(root/"inputs",target_is_directory=True)
    weight=root/"weights"/(arm+".pt")
    if not weight.exists():weight.symlink_to(src/"weights/static.pt")
    model=Chart.load(base/"chart.pt","cuda");frames=np.load(src/"cache/static.npy",mmap_mode="r")
    cache=base/"cache.npy";tmp=cache.with_suffix(".part")
    h=np.lib.format.open_memmap(tmp,mode="w+",dtype="e",shape=frames.shape)
    for i in range(0,len(h),256):
        x=torch.tensor(frames[i:i+256],device="cuda",dtype=torch.float32)
        h[i:i+len(x)]=model(x).half().cpu().numpy()
    h.flush();del h;tmp.replace(cache)
    h=np.load(cache,mmap_mode="r")
    lookup={e["ep"]:e for e in json.loads((src/"index.json").read_text())};design=src/"static/data/design.json"
    splits=json.loads(design.read_text())["splits"];p=projection(h,lookup,splits["train"])
    shutil.copyfile(design,data/"design.json");np.savez(data/"projections.npz",**p)
    for part,rows in splits.items():
        for row in rows:
            ep=lookup[row["id"]];i=ep["start"];v=project(h[i:i+ep["T"]],p)
            with np.load(src/"static/data/episodes"/row["file"]) as f:q,a=f["q"],f["a"]
            assert len(q)==len(v) and np.isfinite(v).all()
            np.savez(data/"episodes"/row["file"],inertia=v,q=q,a=a)
    with np.load(src/"static/sensor_pairs.npz") as f:ids,rgb=f["episode_tick"],f["rgb"]
    ind=[lookup[int(i)]["start"]+int(t) for i,t in ids]
    np.savez(base/"sensor_pairs.npz",rgb=rgb,episode_tick=ids,v1c=project(h[ind],p))
    atomic(base/"export.json",dict(arm=arm,chart=sha(base/"chart.pt"),projection=sha(data/"projections.npz"),frames=len(h),
        cache=sha(cache),source=sha(src/"cache/static.npy")))
    (base/"features.ready").touch()


if __name__=="__main__":
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    for arm in ARMS:export(Path(sys.argv[1]),arm)
