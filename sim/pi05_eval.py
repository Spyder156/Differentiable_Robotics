"""pi0.5 (LeRobot port of the openpi LIBERO checkpoint) evaluated through OUR simulator harness, so that every controller sees
identical episodes (same tasks, init states, rendering, success test). Observations are built exactly as LeRobot's LIBERO
integration builds them: both cameras rotated 180 degrees, 256x256, float [0,1]; state = [eef pos, axis-angle, gripper qpos].
pi0.5 predicts 50 actions and executes n_action_steps (10) before looking again (its released LIBERO config).
env: SUITES, N_INIT, TASKS, PORT, OUT_TAG, POLICY (lerobot/pi05_libero), N_EXEC (override n_action_steps)."""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import Sim
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors
POL = os.environ.get("POLICY", "lerobot/pi05_libero"); SUITES = os.environ.get("SUITES", "spatial").split(","); N_INIT = int(os.environ.get("N_INIT", "10")); PORT = int(os.environ.get("PORT", "5701"))
TAG = os.environ.get("OUT_TAG", "pi05"); TASKS = os.environ.get("TASKS", "all"); OUT = "/workspace/pi/sim_eval"; os.makedirs(OUT, exist_ok=True); dev = torch.device("cuda")
policy = PI05Policy.from_pretrained(POL).to(dev).eval()
if os.environ.get("N_EXEC"): policy.config.n_action_steps = int(os.environ["N_EXEC"])
pre, post = make_pre_post_processors(policy.config, POL, preprocessor_overrides={"device_processor": {"device": str(dev)}})
print("pi0.5 loaded: chunk", policy.config.chunk_size, "execute", policy.config.n_action_steps, "inference steps", policy.config.num_inference_steps, flush=True)
def to_t(img): return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)[None]
sim = Sim(port=PORT, log=f"/workspace/sim/server_{PORT}.log"); results = []; t_all = time.time()
for suite in SUITES:
    tids = range(10) if TASKS == "all" else [int(x) for x in TASKS.split(",")]
    for tid in tids:
        succ = 0; steps_all = []
        for init in range(N_INIT):
            r = sim.reset(suite, tid, init); policy.reset(); t = 0; done = False; success = False; t_ep = time.time(); max_steps = r["max_steps"]; lang = r["task"]
            if init == 0: print(f"[{suite} task {tid}] '{r['task']}' max {r['max_steps']} steps", flush=True)
            while t < max_steps and not done:
                batch = {"observation.images.image": to_t(r["img"]), "observation.images.image2": to_t(r["wrist"]), "observation.state": torch.from_numpy(r["state"]).float()[None], "task": [lang]}
                with torch.inference_mode(): a = post(policy.select_action(pre(batch)))
                a = a[0].float().cpu().numpy()[:7]; a[6] = 1.0 if a[6] > 0 else -1.0; a[:6] = np.clip(a[:6], -1, 1)
                r = sim.step(a); t += 1; done = r["done"]; success = r["success"]
                if t % 50 == 0 and init == 0 and tid == (0 if TASKS == "all" else int(TASKS.split(",")[0])): print(f"    step {t}  {(time.time()-t_ep)/t*1000:.0f} ms/step", flush=True)
            succ += int(success); steps_all.append(t); print(f"[{suite} task {tid} init {init}] {'SUCCESS' if success else 'fail'} steps {t}  ({time.time()-t_all:.0f}s)", flush=True)
        results.append(dict(suite=suite, task=tid, n=N_INIT, success=succ / N_INIT, mean_steps=float(np.mean(steps_all))))
        json.dump(dict(policy=POL, n_action_steps=policy.config.n_action_steps, results=results), open(os.path.join(OUT, f"{TAG}.json"), "w"), indent=1); print(f"== {suite} task {tid}: success {succ}/{N_INIT}", flush=True)
sim.close()
for suite in SUITES: rs = [x for x in results if x["suite"] == suite]; print(f"SUITE {suite}: success {np.mean([x['success'] for x in rs]):.3f} over {len(rs)} tasks x {N_INIT}", flush=True)
print("DONE pi05_eval", flush=True)
