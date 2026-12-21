"""Stage 0a probe: does a frozen, smooth latent of real LIBERO frames turn where movements change?

For each feature set and metric, run flow.py steps 3-7 per episode and test the turning angle series against
gripper command events (the only ground-truth movement boundaries we have):
  event ratio      mean theta within +-W frames of an event / mean theta elsewhere
  null z           the same statistic under 200 circular shifts of the event positions (per episode), pooled
  concentration    share of total turning inside event windows / share of steps inside them
  boundary dist    with M = #events+1 slots: median |nearest predicted boundary - event| in frames,
                   against equal-length chunking with the same M
Conventions: frames t=0..T-1 at 10 fps; step s is between frame s and s+1; theta[s] is the turn at the boundary
into step s. A gripper event at frame f (first frame with the new command sign) is mapped to step f.
"""
import os, json, glob, time
import numpy as np
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import flow

ROOT = "/media/raghav/HardDrive1/ActionTokenisation/data/libero_subset/features_dinov2b"
OUT = "/home/raghav/workspace/research-vault-projects/Action-Tokenisation/probe/results"
W = 5          # event window half-width, frames
SIGMA = 0.05   # slot softness for the boundary test
NULL = 200
rng = np.random.default_rng(0)

files = sorted(glob.glob(os.path.join(ROOT, "episode_*.npz")))
eps = [dict(np.load(f)) for f in files]
print("episodes", len(eps), "frames", sum(len(e["state"]) for e in eps))

# ------------------------------------------------------------------ events: gripper command sign changes
def events(e):
    g = np.sign(e["actions"][:, 6])
    ch = np.where(np.diff(g) != 0)[0] + 1          # first frame with the new sign
    return ch
n_ev = [len(events(e)) for e in eps]
print("gripper events per episode: min %d  median %d  max %d  total %d" % (min(n_ev), int(np.median(n_ev)), max(n_ev), sum(n_ev)))
# sanity: command +1 should be followed by fingers closing (state[6] decreasing)
e0 = eps[0]; f0 = events(e0)[0]
print("sanity ep0: cmd at frame %d -> %+.0f; finger[6] %.3f -> %.3f over next 6 frames (expect decrease if +1)" % (
    f0, e0["actions"][f0, 6], e0["state"][f0, 6], e0["state"][min(f0 + 6, len(e0["state"]) - 1), 6]))

# ------------------------------------------------------------------ feature sets (per-frame vectors)
def blocks(e):
    return {
        "cls_main": e["cls_main"].astype(np.float32),
        "patch_main": e["patch_main"].reshape(len(e["state"]), -1).astype(np.float32),
        "cls_wrist": e["cls_wrist"].astype(np.float32),
        "patch_wrist": e["patch_wrist"].reshape(len(e["state"]), -1).astype(np.float32),
        "proprio": e["state"].astype(np.float32),
    }
# per-block scale: mean step norm over the whole set, so concatenations don't let 12288-dim blocks drown 8 dims
scale = {}
for k in ["cls_main", "patch_main", "cls_wrist", "patch_wrist", "proprio"]:
    d = np.concatenate([np.diff(blocks(e)[k], axis=0) for e in eps])
    scale[k] = float(np.linalg.norm(d, axis=1).mean())
print("mean step norm per block:", {k: round(v, 4) for k, v in scale.items()})

SETS = {
    "CLS main":            ["cls_main"],
    "patches main":        ["patch_main"],
    "CLS+patches main":    ["cls_main", "patch_main"],
    "CLS+patches wrist":   ["cls_wrist", "patch_wrist"],
    "proprio":             ["proprio"],
    "all (block-scaled)":  ["cls_main", "patch_main", "cls_wrist", "patch_wrist", "proprio"],
}
def features(e, names):
    b = blocks(e)
    return np.concatenate([b[n] / scale[n] for n in names], axis=1)

# ------------------------------------------------------------------ statistics
def window_mask(T_steps, ev):
    m = np.zeros(T_steps, bool)
    for f in ev:
        m[max(0, f - W): min(T_steps, f + W + 1)] = True
    return m

def stats_for(theta_list, ev_list):
    inside, outside, conc_num, conc_den = [], [], 0.0, 0
    zs = []
    for th, ev in zip(theta_list, ev_list):
        th = th[1:]  # theta[0] is undefined
        S = len(th)
        if len(ev) == 0 or S < 2 * W + 2:
            continue
        m = window_mask(S, ev - 1)
        inside.append(th[m].mean()); outside.append(th[~m].mean())
        conc_num += th[m].sum() / th.sum(); conc_den += m.mean()
        # per-episode null: circular shifts of the event set
        obs = th[m].mean()
        null = np.array([th[np.roll(m, int(rng.integers(S)))].mean() for _ in range(NULL)])
        zs.append((obs - null.mean()) / (null.std() + 1e-12))
    inside, outside, zs = map(np.array, (inside, outside, zs))
    return dict(event_ratio=float(inside.mean() / outside.mean()), z_mean=float(zs.mean()),
                frac_episodes_z_gt_2=float((zs > 2).mean()), concentration=float(conc_num / conc_den),
                in_deg=float(np.degrees(inside.mean())), out_deg=float(np.degrees(outside.mean())), n=int(len(zs)))

def boundary_stats(c_list, ev_list):
    d_ours, d_uni = [], []
    for c, ev in zip(c_list, ev_list):
        if len(ev) == 0:
            continue
        S = len(c); M = len(ev) + 1
        B, _ = flow.partition(c, M, SIGMA)
        am = B.argmax(0)
        b_ours = np.where(np.diff(am) != 0)[0] + 1              # step index where the owning slot changes
        b_uni = np.round(np.arange(1, M) * S / M).astype(int)   # equal-length chunking with the same M
        for f in ev:
            d_ours.append(np.abs(b_ours - (f - 1)).min() if len(b_ours) else S)
            d_uni.append(np.abs(b_uni - (f - 1)).min())
    d_ours, d_uni = np.array(d_ours), np.array(d_uni)
    return dict(median_dist_ours=float(np.median(d_ours)), median_dist_uniform=float(np.median(d_uni)),
                within5_ours=float((d_ours <= 5).mean()), within5_uniform=float((d_uni <= 5).mean()))

# ------------------------------------------------------------------ run
results = {}
series = {}  # keep theta/c for plotting a few episodes
ev_list = [events(e) for e in eps]
t0 = time.time()
KEEP = {"CLS main | identity", "proprio | identity", "all (block-scaled) | PCA-32"}  # series kept for plots
for sname, names in SETS.items():
    H = [features(e, names) for e in eps]  # per-episode (T, D) float32
    D = H[0].shape[1]
    metrics = {"identity": None}
    if D > 32:
        # fit the PCA metric on a fixed random subsample of steps (8000 rows, float32) to bound memory;
        # a 32-dim subspace estimate does not need all 18k rows
        deltas = np.concatenate([h[1:] - h[:-1] for h in H]).astype(np.float32)
        sub = deltas[np.random.default_rng(0).choice(len(deltas), size=min(8000, len(deltas)), replace=False)]
        del deltas
        pca = PCA(n_components=32, svd_solver="randomized", random_state=0, copy=False).fit(sub)
        metrics["PCA-32"] = pca.components_.astype(np.float64)
        metrics["PCA-8"] = pca.components_[:8].astype(np.float64)
        ev_var = float(pca.explained_variance_ratio_.sum())
        del sub
    else:
        ev_var = 1.0
    for mname, P in metrics.items():
        outs = [flow.run(h, P=P, M=3, sigma=SIGMA) for h in H]
        th = [o["theta"] for o in outs]; cs = [o["c"] for o in outs]
        r = stats_for(th, ev_list); r.update(boundary_stats(cs, ev_list))
        r["lag1_autocorr"] = float(np.mean([np.corrcoef(o["theta"][1:-1], o["theta"][2:])[0, 1] for o in outs]))
        r["dims"] = int(D); r["pca_var_explained"] = ev_var if mname != "identity" else None
        results[f"{sname} | {mname}"] = r
        if f"{sname} | {mname}" in KEEP or (sname not in ("proprio", "all (block-scaled)")):
            series[f"{sname} | {mname}"] = (th, cs)
        del outs
        print(f"{sname:20s} {mname:9s} D={D:6d}  ratio {r['event_ratio']:.2f}  z {r['z_mean']:+.2f}  eps(z>2) {r['frac_episodes_z_gt_2']:.2f}  "
              f"conc {r['concentration']:.2f}  in/out {r['in_deg']:.1f}/{r['out_deg']:.1f} deg  bdist ours/uni {r['median_dist_ours']:.0f}/{r['median_dist_uniform']:.0f}  "
              f"w5 {r['within5_ours']:.2f}/{r['within5_uniform']:.2f}  ac1 {r['lag1_autocorr']:.2f}   {time.time()-t0:.0f}s", flush=True)
    del H

json.dump(results, open(os.path.join(OUT, "probe_results.json"), "w"), indent=1)

# ------------------------------------------------------------------ plots
keys = list(results)
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
y = np.arange(len(keys))
ax[0].barh(y, [results[k]["event_ratio"] for k in keys], color="#1b2230"); ax[0].axvline(1, color="#999", lw=1)
ax[0].set_title("mean θ near gripper events / elsewhere"); ax[0].set_yticks(y); ax[0].set_yticklabels(keys, fontsize=8)
ax[1].barh(y, [results[k]["z_mean"] for k in keys], color="#1b2230"); ax[1].axvline(2, color="#999", lw=1, ls="--")
ax[1].set_title("mean per-episode z vs shuffled events"); ax[1].set_yticks(y); ax[1].set_yticklabels([])
ax[2].barh(y - 0.2, [results[k]["within5_ours"] for k in keys], height=0.4, color="#1b2230", label="turning clock")
ax[2].barh(y + 0.2, [results[k]["within5_uniform"] for k in keys], height=0.4, color="#b0b7c3", label="equal-length chunks")
ax[2].set_title("events within 5 frames of a predicted boundary"); ax[2].set_yticks(y); ax[2].set_yticklabels([]); ax[2].legend(fontsize=8)
for a in ax: a.grid(axis="x", color="#e6e6e6"); a.set_axisbelow(True)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "summary.png"), dpi=130); plt.close()

# per-episode panels for four episodes, best image config vs proprio vs CLS-only identity
show = [0, 25, 50, 75]
best_img = max([k for k in keys if not k.startswith("proprio") and not k.startswith("all")], key=lambda k: results[k]["z_mean"])
configs = ["CLS main | identity", best_img, "proprio | identity", "all (block-scaled) | PCA-32"]
fig, axes = plt.subplots(len(show), len(configs), figsize=(4.2 * len(configs), 2.6 * len(show)), sharex=False)
for i, ei in enumerate(show):
    ev = ev_list[ei]; T = len(eps[ei]["state"])
    for j, k in enumerate(configs):
        th, cs = series[k]; a = axes[i, j]
        a.plot(np.degrees(th[ei][1:]), color="#1b2230", lw=1)
        a2 = a.twinx(); a2.plot(cs[ei], color="#0b7285", lw=1.2, alpha=.8); a2.set_ylim(0, 1); a2.set_yticks([])
        for f in ev: a.axvline(f - 1, color="#e34948", lw=1, ls="--")
        a.set_ylim(0, 180); a.set_title(f"ep {int(eps[ei]['episode_index'])} · {k}", fontsize=8); a.tick_params(labelsize=7)
        if j == 0: a.set_ylabel("θ (deg)", fontsize=8)
        if i == len(show) - 1: a.set_xlabel("step", fontsize=8)
plt.suptitle("black: turning angle θ_s · teal: clock c_s · red dashed: gripper command change", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "episodes.png"), dpi=120); plt.close()

with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
    f.write("# Stage 0a probe: turning of frozen DINOv2-B latents on 100 LIBERO episodes (2026-12-19)\n\n")
    f.write(f"Episodes {len(eps)}, gripper events {sum(n_ev)}, window ±{W} frames, null = {NULL} circular shifts per episode, σ = {SIGMA}.\n\n")
    f.write("| feature set / metric | dims | θ near events / elsewhere | mean z | episodes z>2 | turning concentration | median boundary dist ours / uniform | events within 5 frames ours / uniform | lag-1 autocorr of θ |\n|---|---|---|---|---|---|---|---|---|\n")
    for k in keys:
        r = results[k]
        f.write(f"| {k} | {r['dims']} | {r['event_ratio']:.2f} ({r['in_deg']:.0f}°/{r['out_deg']:.0f}°) | {r['z_mean']:+.2f} | {r['frac_episodes_z_gt_2']:.2f} | {r['concentration']:.2f} | {r['median_dist_ours']:.0f} / {r['median_dist_uniform']:.0f} | {r['within5_ours']:.2f} / {r['within5_uniform']:.2f} | {r['lag1_autocorr']:.2f} |\n")
    f.write("\nRatio and concentration of 1.0 mean no relation to events. Boundary test uses M = events+1 slots per episode.\n")
print("wrote", OUT)
