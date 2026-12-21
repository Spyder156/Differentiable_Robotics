"""Plumbing: replay recorded demo actions in the simulator from the matching init state. If the action convention (scale, order,
gripper sign) and the init-state <-> demo correspondence are right, the replay reaches the same states and succeeds."""
import os, sys, json, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import Sim
ROOT = "/workspace/aktok"; FR = os.path.join(ROOT, "frames224"); index = json.load(open(os.path.join(FR, "index.json"))); STATE = np.load(os.path.join(FR, "all_state.npy"))
tasks = {re.sub(r"[^a-z0-9 ]", "", v.lower()).strip(): int(k) for k, v in json.load(open(os.path.join(ROOT, "tasks.json"))).items()}
sim = Sim(port=int(os.environ.get("PORT", "5602")), log="/workspace/sim/server_replay.log"); suite = os.environ.get("SUITE", "object"); tid = int(os.environ.get("TID", "0"))
r = sim.reset(suite, tid, 0); task = tasks[re.sub(r"[^a-z0-9 ]", "", r["task"].lower()).strip()]; eps = [e for e in index if e["task"] == task]; print(f"sim {suite} task {tid} '{r['task']}' = dataset task {task}, {len(eps)} demos, {r['n_init']} init states", flush=True)
for j in range(int(os.environ.get("N", "4"))):
    e = eps[j]; z = np.load(os.path.join(FR, f"episode_{e['ep']:06d}.npz")); acts = z["actions"]; st = STATE[e["start"]:e["start"] + e["T"]]
    best = None
    for init in [j] + [k for k in range(min(10, r["n_init"])) if k != j]:   # try the matching init first, then others: which init state does this demo start from?
        rr = sim.reset(suite, tid, init); d0 = np.linalg.norm(rr["state"][:3] - st[0, :3])
        if best is None or d0 < best[0]: best = (d0, init)
        if d0 < 0.01: break
    d0, init = best; rr = sim.reset(suite, tid, init); errs = []; success = False
    for t in range(len(acts)):
        rr = sim.step(acts[t]); errs.append(np.linalg.norm(rr["state"][:3] - st[min(t + 1, len(st) - 1), :3])); success = success or rr["success"]
        if rr["done"]: break
    print(f"demo ep {e['ep']} ({len(acts)} steps): closest init {init} (start eef err {d0*100:.1f} cm); replay {'SUCCESS' if success else 'fail'} at step {t+1}; eef err vs demo: mean {np.mean(errs)*100:.1f} cm, final {errs[-1]*100:.1f} cm", flush=True)
sim.close(); print("DONE replay")
