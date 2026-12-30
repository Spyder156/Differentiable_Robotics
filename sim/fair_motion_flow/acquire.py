"""Fetch the public released demonstration split directly and build a dual-view pixel bank."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import requests

ROOT=Path("/workspace/fair_flow")
REV="a4336d589d589045d1c56423ffdf3b88a0e19b1f"
BASE=f"https://huggingface.co/datasets/physical-intelligence/libero/resolve/{REV}/"


def fetch(rel, path):
    if path.is_file():
        return
    for attempt in range(8):
        try:
            with requests.get(BASE+rel,stream=True,timeout=(20,90)) as resp:
                resp.raise_for_status()
                with path.with_suffix(".part").open("wb") as dst:
                    for chunk in resp.iter_content(1<<20):
                        dst.write(chunk)
            path.with_suffix(".part").replace(path)
            return
        except (requests.RequestException,OSError):
            if attempt==7:raise
            time.sleep(min(45,2**attempt))


def panel(row):
    episode,task=row["id"],row["task"]
    data=ROOT/"data"
    target=data/f"ep{episode}.npz"
    if target.exists():
        return
    parquet=data/f"ep{episode}.parquet"
    rel=f"data/chunk-{episode//1000:03d}/episode_{episode:06d}.parquet"
    fetch(rel,parquet)
    table=pq.read_table(parquet,columns=["frame_index","episode_index","task_index","state","actions","image","wrist_image"]).to_pydict()
    n=len(table["frame_index"])
    assert table["frame_index"]==list(range(n)) and set(table["episode_index"])=={episode} and set(table["task_index"])=={task}
    rgb=np.empty((n,2,64,64,3),dtype="u1")
    for k,key in enumerate(("image","wrist_image")):
        for j,frame in enumerate(table[key]):
            with Image.open(io.BytesIO(frame["bytes"])) as image:
                rgb[j,k]=np.asarray(image.convert("RGB").resize((64,64),Image.Resampling.BICUBIC))
    with target.with_suffix(".part").open("wb") as f:
        np.savez(f,rgb=rgb,q=np.asarray(table["state"],"f"),a=np.asarray(table["actions"],"f"),task=task)
    target.with_suffix(".part").replace(target)


def main():
    (ROOT/"data").mkdir(exist_ok=True)
    fetch("meta/tasks.jsonl",ROOT/"public_tasks.jsonl")
    rows=json.loads((ROOT/"episodes.json").read_text())
    assert len(rows)==1314 and len({r["id"] for r in rows})==len(rows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for j,_ in enumerate(pool.map(panel,rows)):
            if j%50==0:print("Processed",j+1,flush=True)
    manifest={}
    for row in rows:
        p=ROOT/"data"/f"ep{row['id']}.npz"
        with p.open("rb") as f:manifest[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
    (ROOT/"data_manifest.json").write_text(json.dumps(manifest))
    (ROOT/"data.ready").touch()


if __name__=="__main__":main()

