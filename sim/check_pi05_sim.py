"""Plumbing: pi0.5 inside our simulator on a known demo <-> init pair (object task 0, init 1 <-> demo 813). The reset observation
matches the demo's first frame, so pi0.5's first chunk should match the demo's first actions; then the closed loop should
track the demo's end-effector path. Prints both."""
import os, sys, glob, numpy as np, torch, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_client import Sim
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors
POL = os.environ.get("POLICY", "lerobot/pi05_libero"); dev = torch.device("cuda"); policy = PI05Policy.from_pretrained(POL).to(dev).eval(); pre, post = make_pre_post_processors(policy.config, POL, preprocessor_overrides={"device_processor": {"device": str(dev)}})
d = pq.read_table(sorted(glob.glob("/workspace/data/libero_full/data/*/episode_*.parquet"))[813]).to_pandas(); gt = np.stack([np.asarray(a, np.float32) for a in d["actions"]]); st = np.stack([np.asarray(s, np.float32) for s in d["state"]])
def to_t(img): return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)[None]
def batch_of(r, lang): return {"observation.images.image": to_t(r["img"]), "observation.images.image2": to_t(r["wrist"]), "observation.state": torch.from_numpy(r["state"]).float()[None], "task": [lang]}
sim = Sim(port=int(os.environ.get("PORT", "5796")), log="/workspace/sim/server_check_sim.log"); r = sim.reset("object", 0, 1); lang = r["task"]; print("task:", lang)
policy.reset()
with torch.inference_mode(): chunk = post(policy.predict_action_chunk(pre(batch_of(r, lang))))[0].float().cpu().numpy()
print("pi0.5 first 5 actions in sim :", np.round(chunk[:5], 2).tolist()); print("demo first 5 actions          :", np.round(gt[:5], 2).tolist()); print("L1 over 10:", float(np.abs(chunk[:10] - gt[:10]).mean()))
policy.reset(); errs = []; acts = []
for t in range(len(gt)):
    with torch.inference_mode(): a = post(policy.select_action(pre(batch_of(r, lang))))[0].float().cpu().numpy()[:7]
    acts.append(a.copy()); a[6] = 1.0 if a[6] > 0 else -1.0; a[:6] = np.clip(a[:6], -1, 1); r = sim.step(a); errs.append(np.linalg.norm(r["state"][:3] - st[min(t + 1, len(st) - 1), :3]))
    if r["done"]: print("SUCCESS at step", t + 1); break
    if t in (0, 9, 10, 19, 20): print(f"  t={t}: action {np.round(a, 2).tolist()} | demo {np.round(gt[t], 2).tolist()} | eef err {errs[-1]*100:.1f} cm")
print(f"closed loop: {len(errs)} steps, eef error vs demo mean {np.mean(errs)*100:.1f} cm, final {errs[-1]*100:.1f} cm, success {bool(r['success'])}")
A = np.array(acts); print("action stats over episode: mean |xyz| %.2f, gripper closes at step %s" % (np.abs(A[:, :3]).mean(), int(np.argmax(A[:, 6] > 0)) if (A[:, 6] > 0).any() else "never"))
sim.close(); print("DONE check pi05 sim")
