"""Diagnostic: do the surfaces have repeatable, concentrated turns at motion boundaries?
For 12 demos of one task: eef speed (state) with gripper events; velocity-change profile r_w(t) = |D_after - D_before| /
(|D_before| + |D_after|) with D = net displacement over w frames, on smoothed DINO (cls+grid, sigma 4) and Inertia v1b raw;
surface speed |h_{t+1}-h_t| (normalised by its 90th pct)."""
import glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
D = "/media/raghav/HardDrive1/ActionTokenisation/data/heldout_feats_v1b"; TASK = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 0; W = 5
def vchange(h, w):
    h = np.asarray(h, np.float64); T = len(h); r = np.full(T, np.nan)
    for t in range(w, T - w):
        a = h[t] - h[t - w]; b = h[t + w] - h[t]; r[t] = np.linalg.norm(b - a) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-9)
    return r
def turn(h, w):
    h = np.asarray(h, np.float64); T = len(h); r = np.full(T, np.nan)
    for t in range(w, T - w):
        a = h[t] - h[t - w]; b = h[t + w] - h[t]; r[t] = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1)))
    return r
demos = []
for f in sorted(glob.glob(f"{D}/episode_*.npz")):
    z = np.load(f)
    if int(z["task_index"]) == TASK: demos.append(z)
demos = demos[:12]; print("demos", len(demos))
fig, ax = plt.subplots(len(demos), 4, figsize=(22, 1.6 * len(demos)), sharex="col")
for i, z in enumerate(demos):
    st = z["state"]; act = z["actions"]; T = len(st); t = np.arange(T) / (T - 1)
    ev = np.where(np.diff(np.sign(act[:, 6])) != 0)[0] + 1
    sp = np.r_[np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1), 0]
    fr = gaussian_filter1d(z["frozen"].astype(np.float32), 4, axis=0, mode="nearest"); tr = z["trained"].astype(np.float32)
    for j, (name, h) in enumerate([("eef", None), ("DINO smoothed s4", fr), ("Inertia v1b raw", tr), ("Inertia v1b smoothed s2", gaussian_filter1d(tr, 2, axis=0, mode="nearest"))]):
        a = ax[i, j]
        if h is None:
            a.plot(t, sp / (np.percentile(sp, 90) + 1e-9), "k", lw=1); a.plot(t, np.r_[np.abs(np.diff(st[:, 6])), 0] / (np.abs(np.diff(st[:, 6])).max() + 1e-9), "g", lw=1)
        else:
            a.plot(t, vchange(h, W), "r", lw=1, label="vel-change r_5"); a.plot(t, turn(h, W) / 180, "b", lw=0.8, label="turn/180 w5")
            ssp = np.r_[np.linalg.norm(np.diff(h, axis=0), axis=1), 0]; a.plot(t, ssp / (np.percentile(ssp, 90) + 1e-9), "k", lw=0.8, alpha=0.6, label="speed/p90")
        for f_ in ev: a.axvline(f_ / (T - 1), color="orange", lw=1.2)
        a.set_ylim(0, 1.3); a.set_yticks([])
        if i == 0: a.set_title(name + ("  (black eef speed, green finger speed, orange gripper cmd flips)" if h is None else "  (red r_5, blue turn/180, black speed)"), fontsize=9)
fig.tight_layout(); fig.savefig(f"/tmp/claude-1000/-home-raghav-workspace-research-vault-projects-Action-Tokenisation/b25a2c93-220c-4066-8e08-ce8149f24c37/scratchpad/diag_task{TASK}.png", dpi=80); print("saved")
