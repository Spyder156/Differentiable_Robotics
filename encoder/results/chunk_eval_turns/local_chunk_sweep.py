import glob, sys, numpy as np
sys.path.insert(0, "/home/raghav/workspace/research-vault-projects/Action-Tokenisation/encoder")
from scipy.ndimage import gaussian_filter1d
from chunk_turns import chunk_turns
D = "/media/raghav/HardDrive1/ActionTokenisation/data/heldout_feats_v1b"; rng = np.random.default_rng(0)
demos = []
for f in sorted(glob.glob(f"{D}/episode_*.npz")):
    z = np.load(f); fr = z["frozen"].astype(np.float32); tr = z["trained"].astype(np.float32)
    demos.append(dict(task=int(z["task_index"]), act=z["actions"], state=z["state"], surf={"DINO s4": gaussian_filter1d(fr, 4, axis=0, mode="nearest"), "DINO s2": gaussian_filter1d(fr, 2, axis=0, mode="nearest"), "v1b raw": tr, "v1b s2": gaussian_filter1d(tr, 2, axis=0, mode="nearest")}))
def events(a): g = np.sign(a[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
def eef_stops(st):   # ground-truth-ish motion boundaries from the robot state: local minima of eef speed below 30th pct, >=5 apart
    sp = np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1); sp = gaussian_filter1d(sp, 1.5); thr = np.percentile(sp, 30)
    return [t for t in range(3, len(sp) - 3) if sp[t] < thr and sp[t] == sp[t - 3:t + 4].min()]
def evaluate(sname, prom, W, dist=5):
    nch, lens, hit, hitr, shit, shitr, pos = [], [], [], [], [], [], {}
    for d in demos:
        h = d["surf"][sname]; T = len(h); cuts = chunk_turns(h, prom, dist, W); inner = cuts[1:-1]; ev = events(d["act"]); st = eef_stops(d["state"])
        nch.append(len(cuts) - 1); lens += np.diff(cuts).tolist(); pos.setdefault(d["task"], []).extend([x / (T - 1) for x in inner])
        if inner:
            rnd = [rng.choice(np.arange(1, T - 1), len(inner), replace=False) for _ in range(10)]
            if ev: hit.append(np.mean([min(abs(x - f) for x in inner) <= 4 for f in ev])); hitr.append(np.mean([np.mean([min(abs(x - f) for x in r) <= 4 for f in ev]) for r in rnd]))
            if st: shit.append(np.mean([min(abs(x - f) for x in inner) <= 4 for f in st])); shitr.append(np.mean([np.mean([min(abs(x - f) for x in r) <= 4 for f in st]) for r in rnd]))
    rep = []
    for task, p in pos.items():
        if len(p) < 20: continue
        hist = np.histogram(p, bins=40, range=(0, 1))[0]; null = np.array([np.histogram(rng.uniform(0, 1, len(p)), bins=40, range=(0, 1))[0].max() for _ in range(200)]); rep.append(hist.max() / np.percentile(null, 95))
    print(f"{sname:9s} prom {prom:<4} W {str(W):12s} chunks {np.median(nch):4.0f}  len p10/med/p90 {np.percentile(lens,10):3.0f}/{np.median(lens):3.0f}/{np.percentile(lens,90):3.0f}  repeat {np.mean(rep):.2f}  gripper-hit {np.mean(hit):.2f}/{np.mean(hitr):.2f}  stop-hit {np.mean(shit):.2f}/{np.mean(shitr):.2f}", flush=True)
for sname in ["DINO s4", "DINO s2", "v1b raw", "v1b s2"]:
    for W in [(5,), (3, 5, 8), (5, 8, 12)]:
        for prom in [0.1, 0.15, 0.2, 0.3]:
            evaluate(sname, prom, W)
