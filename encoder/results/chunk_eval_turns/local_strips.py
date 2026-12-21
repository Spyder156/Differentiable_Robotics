import glob, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/raghav/workspace/research-vault-projects/Action-Tokenisation/encoder")
from scipy.ndimage import gaussian_filter1d
from chunk_turns import chunk_turns, velocity_change
D = "/media/raghav/HardDrive1/ActionTokenisation/data/heldout_feats_v1b"; TASK = int(sys.argv[1]); PAL = plt.get_cmap("tab20")
def events(a): g = np.sign(a[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
def eef_stops(st):
    sp = gaussian_filter1d(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1), 1.5); thr = np.percentile(sp, 30)
    return [t for t in range(3, len(sp) - 3) if sp[t] < thr and sp[t] == sp[t - 3:t + 4].min()]
demos = [np.load(f) for f in sorted(glob.glob(f"{D}/episode_*.npz"))]; demos = [z for z in demos if int(z["task_index"]) == TASK][:11]
cfgs = [("DINO s4, prom 0.1, W5", lambda z: gaussian_filter1d(z["frozen"].astype(np.float32), 4, axis=0, mode="nearest"), 0.1, (5,)),
        ("DINO s4, prom 0.15, W(3,5,8)", lambda z: gaussian_filter1d(z["frozen"].astype(np.float32), 4, axis=0, mode="nearest"), 0.15, (3, 5, 8)),
        ("Inertia v1b s2, prom 0.1, W(3,5,8)", lambda z: gaussian_filter1d(z["trained"].astype(np.float32), 2, axis=0, mode="nearest"), 0.1, (3, 5, 8)),
        ("Inertia v1b s2, prom 0.2, W5", lambda z: gaussian_filter1d(z["trained"].astype(np.float32), 2, axis=0, mode="nearest"), 0.2, (5,))]
fig, ax = plt.subplots(len(cfgs), 1, figsize=(16, 3.2 * len(cfgs)))
for i, (name, fn, prom, W) in enumerate(cfgs):
    a = ax[i]
    for r_, z in enumerate(demos):
        h = fn(z); T = len(h); cuts, prof, _ = chunk_turns(h, prom, 5, W, return_profile=True)
        for k, (s, t) in enumerate(zip(cuts[:-1], cuts[1:])): a.barh(r_, (t - s) / T, left=s / T, height=0.55, color=PAL(k % 20))
        a.plot(np.arange(T) / T, r_ + 0.3 + 0.5 * prof, color="k", lw=0.6, alpha=0.7)
        for f in events(z["actions"]): a.plot([f / T, f / T], [r_ - 0.45, r_ + 0.45], color="k", lw=1.6)
        for f in eef_stops(z["state"]): a.plot(f / T, r_ - 0.42, marker="^", color="red", ms=4)
    a.set_xlim(0, 1); a.set_yticks([]); a.set_title(f"{name}: chunks of {len(demos)} demos of task {TASK} (colours), black ticks = gripper flips, red triangles = eef stops, thin line = velocity-change profile", fontsize=9)
fig.tight_layout(); fig.savefig(f"/tmp/claude-1000/-home-raghav-workspace-research-vault-projects-Action-Tokenisation/b25a2c93-220c-4066-8e08-ce8149f24c37/scratchpad/strips_task{TASK}.png", dpi=75); print("saved")
