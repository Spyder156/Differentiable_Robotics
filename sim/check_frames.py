"""Plumbing check: does the simulator's reset frame (rotated, resized to 224) match the dataset's first frame of the same task?
For each suite, task 0, init 0: compare with frames224 episode whose task_index matches and is the first demo of that task."""
import os, json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import Sim
from PIL import Image
ROOT = "/workspace/aktok"; FR = os.path.join(ROOT, "frames224"); index = json.load(open(os.path.join(FR, "index.json"))); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r")
tasks = json.load(open(os.path.join(ROOT, "tasks.json"))) if os.path.exists(os.path.join(ROOT, "tasks.json")) else None
sim = Sim(); out = []
for suite, base in [("10", 0), ("goal", 10), ("object", 20), ("spatial", 30)]:
    for tid in [0, 3]:
        task_index = base + tid; eps = [e for e in index if e["task"] == task_index]
        if not eps: continue
        r = sim.reset(suite, tid, 0); s = np.asarray(Image.fromarray(r["img"]).resize((224, 224), Image.BICUBIC)).astype(np.float32)
        best = None
        for e in eps[:3]:
            d = img[e["start"]].astype(np.float32); err = np.abs(s - d).mean(); err_rot = np.abs(s[::-1, ::-1] - d).mean()
            if best is None or err < best[0]: best = (err, err_rot, e["ep"])
        print(f"suite {suite:8s} task {tid} (index {task_index}) '{r['task'][:50]}': mean |sim - dataset| = {best[0]:.1f}  (if sim were NOT rotated: {best[1]:.1f})  vs demo ep {best[2]}; state sim {np.round(r['state'][:3],3)}", flush=True)
        out.append(dict(suite=suite, task=tid, err=best[0], err_unrot=best[1]))
        Image.fromarray(np.concatenate([s.astype(np.uint8), img[[e for e in index if e['ep'] == best[2]][0]['start']]], 1)).save(f"/workspace/sim/check_{suite}_{tid}.png")
sim.close(); json.dump(out, open("/workspace/sim/check_frames.json", "w"), indent=1); print("DONE check")
