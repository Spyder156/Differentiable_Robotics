"""Stream verified full-resolution proposal windows from the prepared public parquet archive."""
import argparse
import io
import sys
import tarfile
from pathlib import Path
import json

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("windows",type=Path);parser.add_argument("source",type=Path)
    a=parser.parse_args()
    manifest=json.load(sys.stdin) if str(a.windows)=="-" else json.loads(a.windows.read_text())
    with tarfile.open(mode="w|",fileobj=sys.stdout.buffer) as tar:
        for spec in manifest:
            eid=spec["episode"];task=spec["task"];idx=np.array(spec["ticks"])
            archive=a.source/f"ep{eid}.parquet"
            if not archive.is_file():archive=a.source/f"chunk-{eid//1000:03d}"/f"episode_{eid:06d}.parquet"
            raw=pq.read_table(archive,columns=["task_index","episode_index","frame_index","image","wrist_image","actions","state"]).to_pydict()
            n=len(raw["state"])
            if (set(raw["task_index"])!={task} or set(raw["episode_index"])!={eid} or list(raw["frame_index"])!=list(range(n)) or min(idx)<8 or max(idx)+10>n):raise ValueError(archive)
            times=idx[:,None]+np.arange(-8,1,2)
            views={}
            for t in sorted(set(times.ravel())):
                view=[]
                for name in ("image","wrist_image"):
                    with Image.open(io.BytesIO(raw[name][t]["bytes"])) as image:
                        view.append(np.asarray(image.convert("RGB")))
                views[t]=np.stack(view)
            small={t:np.stack([np.asarray(Image.fromarray(im).resize((64,64),Image.Resampling.BICUBIC)) for im in images]) for t,images in views.items()}
            rgb=np.stack([[small[t] for t in line] for line in times])
            q=np.array(raw["state"],dtype="f");action=np.array(raw["actions"],dtype="f")
            # At t=0 the native policy sees no earlier command.
            previous=action[np.maximum(times-1,0)].copy();previous[times==0]=0
            data=io.BytesIO()
            np.savez_compressed(data,current=np.stack([views[t] for t in idx]),rgb=rgb,q=q[times],previous=previous,actions=action[idx[:,None]+np.arange(10)],ticks=idx,task=task)
            info=tarfile.TarInfo(spec["name"]);info.size=data.tell();data.seek(0);tar.addfile(info,data)

if __name__=="__main__":main()
