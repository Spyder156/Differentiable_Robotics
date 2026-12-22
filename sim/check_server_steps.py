"""Plumbing: does the simulator server survive a long episode on this machine? 300 steps with small actions, two episodes."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import Sim
sim = Sim(port=int(os.environ.get("PORT", "5790")), log=f"/workspace/sim/server_check.log"); t0 = time.time()
for ep in range(2):
    r = sim.reset("spatial", 0, ep); n = 0
    for t in range(300):
        r = sim.step([0.1 * np.sin(t / 10), 0, 0, 0, 0, 0, -1.0]); n += 1
        if r["done"]: break
    print(f"episode {ep}: {n} steps ok, img {r['img'].shape} wrist {r['wrist'].shape}, {(time.time()-t0)/(n*(ep+1))*1000:.0f} ms/step", flush=True)
sim.close(); print("DONE server check", os.environ.get("MUJOCO_GL"), flush=True)
