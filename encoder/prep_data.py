"""Download all LIBERO demos and decode the third-person camera to 224x224 uint8 arrays, one .npz per episode.
Output: $AKTOK_ROOT/frames224/episode_XXXXXX.npz with img (T,224,224,3) uint8, state (T,8), actions (T,7), task_index.
Suites by task_index (from meta/tasks.jsonl): 0-9 LIBERO-10 (held out), 10-19 Goal, 20-29 Object, 30-39 Spatial.
"""
import os, io, json, glob, time, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
from multiprocessing import Pool
from huggingface_hub import snapshot_download

ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); DATA = os.path.join(ROOT, "data", "libero_full"); OUT = os.path.join(ROOT, "frames224")
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
snapshot_download("physical-intelligence/libero", repo_type="dataset", local_dir=DATA, allow_patterns=["meta/*", "data/*/*.parquet"], max_workers=16)
files = sorted(glob.glob(os.path.join(DATA, "data", "chunk-*", "episode_*.parquet")))
print(f"downloaded {len(files)} episodes in {time.time()-t0:.0f}s", flush=True)
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(DATA, "meta/tasks.jsonl"))}
json.dump(tasks, open(os.path.join(ROOT, "tasks.json"), "w"), indent=1)

def work(f):
    ei = int(os.path.basename(f)[8:14]); dst = os.path.join(OUT, f"episode_{ei:06d}.npz")
    if os.path.exists(dst): return ei, -1
    d = pq.read_table(f, columns=["image", "state", "actions", "task_index"]).to_pandas()
    img = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB").resize((224, 224), Image.BICUBIC)) for c in d["image"].tolist()])
    np.savez(dst, img=img, state=np.stack(d["state"].to_numpy()).astype(np.float32), actions=np.stack(d["actions"].to_numpy()).astype(np.float32),
             task_index=np.int64(d["task_index"].iloc[0]), episode_index=np.int64(ei))
    return ei, len(img)
with Pool(28) as p:
    n = 0
    for i, (ei, T) in enumerate(p.imap_unordered(work, files, chunksize=4)):
        n += max(T, 0)
        if i % 100 == 0: print(f"[{i+1}/{len(files)}] frames so far {n}  {time.time()-t0:.0f}s", flush=True)
print(f"DONE prep: {len(files)} episodes, {time.time()-t0:.0f}s", flush=True)
