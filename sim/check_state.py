"""Plumbing: for a demo <-> init-state pair (object task 0 demo 813 <-> init 1, found by check_replay), compare the simulator's
reset observation with the dataset's first frame: all 8 state dims and both camera images at 256."""
import os, sys, io, glob, numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import Sim
f = sorted(glob.glob("/workspace/data/libero_full/data/*/episode_*.parquet"))[813]; d = pq.read_table(f).to_pandas(); print("episode file", os.path.basename(f), "task", int(d["task_index"].iloc[0]), "frames", len(d))
sim = Sim(port=int(os.environ.get("PORT", "5795")), log="/workspace/sim/server_check_state.log"); r = sim.reset("object", 0, 1)
st_d = np.asarray(d["state"].iloc[0], np.float32); st_s = r["state"]
print("state dataset:", np.round(st_d, 3).tolist()); print("state sim    :", np.round(st_s, 3).tolist()); print("abs diff     :", np.round(np.abs(st_d - st_s), 3).tolist())
img_d = np.asarray(Image.open(io.BytesIO(d["image"].iloc[0]["bytes"])).convert("RGB")); wr_d = np.asarray(Image.open(io.BytesIO(d["wrist_image"].iloc[0]["bytes"])).convert("RGB"))
print("agentview mean |sim - data| %.1f (unrotated %.1f); wrist mean |sim - data| %.1f (unrotated %.1f)" % (np.abs(r["img"].astype(float) - img_d).mean(), np.abs(r["img"][::-1, ::-1].astype(float) - img_d).mean(), np.abs(r["wrist"].astype(float) - wr_d).mean(), np.abs(r["wrist"][::-1, ::-1].astype(float) - wr_d).mean()))
# step 10 demo actions and compare the state again
for t in range(10): r = sim.step(np.asarray(d["actions"].iloc[t], np.float64))
st_d10 = np.asarray(d["state"].iloc[10], np.float32); print("after 10 demo actions: abs state diff", np.round(np.abs(st_d10 - r["state"]), 3).tolist())
sim.close(); print("DONE check state")
