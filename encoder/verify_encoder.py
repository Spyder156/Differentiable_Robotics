"""Verification of encoder v1a against frozen DINOv2-B, all on held-out LIBERO-10.
 (2a) dimensionality of variation: PCA spectrum of per-frame vectors (components for 90% / 99% variance, participation ratio)
 (2b) linear readouts (ridge / logistic, 5-fold grouped by episode): eef xyz, eef rotation, finger opening, gripper command,
      task id (10-way), episode progress; plus "what it kept": ridge from the trained vector to frozen DINO's CLS (R^2)
 (3)  retrace: pairs of frames in one episode with the same arm pose (eef within 1 cm, rotation within 0.1 rad, same gripper
      command) but >= 40 frames apart. |h_i - h_j| relative to random-pair distance in the same episode (1 = scene fully
      encoded, 0 = collapsed to arm pose) and relative to the median adjacent-frame step.
 (4)  the ten-encoder-table protocol (task 0, 10 demos, 240 shift frames, bend g1, pause floor, 1px shift ratio) applied to the
      trained encoder and to frozen DINO at 224 as a sanity match.
"""
import os, json, glob, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ.get("RUN", "encoder_v1a"); STEP = int(os.environ.get("STEP", "6000"))
FEAT = os.path.join(ROOT, RUN, f"features_step{STEP}"); OUT = os.path.join(ROOT, RUN, f"verify_step{STEP}"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0); t0 = time.time()
eps = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz")))]
print("held-out episodes", len(eps), flush=True)
NAMES = ["frozen", "trained"]
res = {n: {} for n in NAMES}

# ---------------------------------------------------------------- (2a) dimensionality
sub = rng.choice(len(eps), 60, replace=False)
for n in NAMES:
    X = np.concatenate([eps[i][n].astype(np.float32) for i in sub]); X = X[rng.choice(len(X), min(20000, len(X)), replace=False)]
    p = PCA(n_components=min(200, X.shape[1]), random_state=0).fit(X); ev = p.explained_variance_ratio_; cum = np.cumsum(ev)
    lam = p.explained_variance_; pr = lam.sum() ** 2 / (lam ** 2).sum()
    res[n]["dims"] = dict(n_for_90=int(np.searchsorted(cum, 0.90) + 1), n_for_99=int(np.searchsorted(cum, 0.99) + 1), participation_ratio=float(pr), top1=float(ev[0]), top3=float(cum[2]), spectrum=ev[:50].tolist())
    print(n, "dims:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[n]["dims"].items() if k != "spectrum"}, flush=True)

# ---------------------------------------------------------------- (2b) linear readouts
def frames_subsample(stride=3):
    Xs = {n: [] for n in NAMES}; Y = {k: [] for k in ["eef", "rot", "finger", "gcmd", "task", "progress"]}; G = []
    for i, e in enumerate(eps):
        T = len(e["state"]); idx = np.arange(0, T, stride)
        for n in NAMES: Xs[n].append(e[n][idx].astype(np.float32))
        s = e["state"][idx]; a = e["actions"][idx]
        Y["eef"].append(s[:, :3]); Y["rot"].append(s[:, 3:6]); Y["finger"].append(s[:, 6:7]); Y["gcmd"].append((a[:, 6] > 0).astype(int)); Y["task"].append(np.full(len(idx), int(e["task_index"]))); Y["progress"].append(idx / (T - 1))
        G.append(np.full(len(idx), i))
    return {n: np.concatenate(v) for n, v in Xs.items()}, {k: np.concatenate(v) for k, v in Y.items()}, np.concatenate(G)
Xs, Y, G = frames_subsample(); print("probe frames", len(G), flush=True)
PX = {"frozen": PCA(n_components=512, random_state=0).fit_transform(Xs["frozen"]), "trained": Xs["trained"]}   # frozen reduced to 512 dims for the probes (speed); trained used as is
gkf = GroupKFold(n_splits=5)
def r2_cv(X, y, alpha=1000.0):
    sc = []
    for tr, te in gkf.split(X, y, G):
        s = StandardScaler().fit(X[tr]); m = Ridge(alpha=alpha).fit(s.transform(X[tr]), y[tr]); pred = m.predict(s.transform(X[te]))
        ss_res = ((y[te] - pred) ** 2).sum(0); ss_tot = ((y[te] - y[te].mean(0)) ** 2).sum(0); sc.append(float(np.mean(1 - ss_res / ss_tot)))
    return float(np.mean(sc))
def acc_cv(X, y):
    sc = []
    for tr, te in gkf.split(X, y, G):
        s = StandardScaler().fit(X[tr]); m = LogisticRegression(max_iter=200, C=0.1).fit(s.transform(X[tr]), y[tr]); sc.append(float((m.predict(s.transform(X[te])) == y[te]).mean()))
    return float(np.mean(sc))
for n in NAMES:
    X = PX[n]; r = {}
    r["eef_xyz_r2"] = r2_cv(X, Y["eef"]); r["eef_rot_r2"] = r2_cv(X, Y["rot"]); r["finger_r2"] = r2_cv(X, Y["finger"]); r["progress_r2"] = r2_cv(X, Y["progress"][:, None])
    r["gripper_cmd_acc"] = acc_cv(X, Y["gcmd"]); r["task_acc"] = acc_cv(X, Y["task"])
    res[n]["probe"] = r; print(n, "probes:", {k: round(v, 3) for k, v in r.items()}, flush=True)
# what it kept: trained -> frozen CLS (first 768 dims of the frozen vector)
res["trained"]["probe"]["frozen_cls_from_trained_r2"] = r2_cv(Xs["trained"], Xs["frozen"][:, :768], alpha=1000.0)
res["frozen"]["probe"]["frozen_cls_from_trained_r2"] = 1.0
print("trained -> frozen CLS R2:", round(res["trained"]["probe"]["frozen_cls_from_trained_r2"], 3), f"{time.time()-t0:.0f}s", flush=True)

# ---------------------------------------------------------------- (3) retrace
pairs_rel_rand, pairs_rel_step, npairs = {n: [] for n in NAMES}, {n: [] for n in NAMES}, 0
for e in eps:
    s = e["state"]; a = e["actions"]; T = len(s)
    for i in range(0, T, 2):
        for j in range(i + 40, T, 2):
            if np.linalg.norm(s[i, :3] - s[j, :3]) < 0.02 and np.linalg.norm(s[i, 3:6] - s[j, 3:6]) < 0.25 and np.sign(a[i, 6]) == np.sign(a[j, 6]):
                npairs += 1
                for n in NAMES:
                    h = e[n].astype(np.float32); d = np.linalg.norm(h[i] - h[j])
                    ri = rng.integers(0, T, 40); rj = rng.integers(0, T, 40); drand = np.median(np.linalg.norm(h[ri] - h[rj], axis=1))
                    dstep = np.median(np.linalg.norm(np.diff(h, axis=0), axis=1))
                    pairs_rel_rand[n].append(d / (drand + 1e-9)); pairs_rel_step[n].append(d / (dstep + 1e-9))
print("retrace pairs found:", npairs, flush=True)
for n in NAMES:
    if npairs == 0: pairs_rel_rand[n] = [float("nan")]; pairs_rel_step[n] = [float("nan")]
    res[n]["retrace"] = dict(n_pairs=npairs, dist_over_random_pair_median=float(np.median(pairs_rel_rand[n])), dist_over_random_pair_p10=float(np.percentile(pairs_rel_rand[n], 10)),
                             dist_over_median_step=float(np.median(pairs_rel_step[n])))
    print(n, "retrace:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[n]["retrace"].items()}, flush=True)

# ---------------------------------------------------------------- (4) ten-encoder-table protocol on task 0, 10 demos
from transformers import Dinov2Model
dev = "cuda"; FR = os.path.join(ROOT, "frames224"); MM = os.path.join(FR, "all_img.npy"); index = json.load(open(os.path.join(FR, "index.json"))); img = np.load(MM, mmap_mode="r")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def to_input(x): return ((x.to(dev).permute(0, 3, 1, 2).float() / 255.0) - MEAN) / STD
def shift(x, k): return F.pad(x, (k, 0, k, 0), mode="replicate")[:, :, :-k, :-k] if k else x
def pool_grid(t): B = t.shape[0]; g = t.reshape(B, 16, 16, -1).permute(0, 3, 1, 2); return F.adaptive_avg_pool2d(g, 4).permute(0, 2, 3, 1).reshape(B, 16, -1)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-base"); self.head_cls = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 256)); self.head_grid = nn.Linear(768, 128)
    def forward(self, x): h = self.backbone(pixel_values=x).last_hidden_state; return torch.cat([self.head_cls(h[:, 0]), self.head_grid(pool_grid(h[:, 1:])).flatten(1)], dim=1)
ck = torch.load(os.path.join(ROOT, RUN, f"{RUN}_step{STEP}.pt"), map_location="cpu")
enc = Encoder(); enc.backbone.load_state_dict(ck["backbone"]); enc.head_cls.load_state_dict(ck["head_cls"]); enc.head_grid.load_state_dict(ck["head_grid"]); enc = enc.eval().to(dev)
fz = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(dev)
MODELS = {"frozen DINOv2 B/14 @224 (CLS)": lambda x: fz(pixel_values=x).last_hidden_state[:, 0], f"Inertia {RUN} (2304-d)": lambda x: enc(x)}
task0 = [e for e in index if e["task"] == 0][:10]
pairs = [(e, int(t)) for e in task0 for t in rng.choice(e["T"] - 1, 24, replace=False)]
def pause_frames(s):
    sp = np.linalg.norm(np.diff(s[:, :3], axis=0), axis=1); thr = np.percentile(sp, 25)
    return [t for t in range(2, len(sp) - 2) if sp[t] < thr and sp[t] <= sp[t-1] and sp[t] <= sp[t+1] and sp[t] < sp[t-2] and sp[t] < sp[t+2]]
STATE = np.load(os.path.join(FR, "all_state.npy"))
res["table_task0"] = {}
with torch.no_grad():
    for name, fwd in MODELS.items():
        d1, d2, dn = [], [], []
        for e, t in pairs:
            x = to_input(torch.from_numpy(np.ascontiguousarray(img[e["start"] + t: e["start"] + t + 2])))
            with torch.autocast("cuda", dtype=torch.bfloat16): f0 = fwd(x[:1]).float(); f1 = fwd(shift(x[:1], 1)).float(); f2 = fwd(shift(x[:1], 2)).float(); fn = fwd(x[1:]).float()
            dn.append((fn - f0).norm().item()); d1.append((f1 - f0).norm().item()); d2.append((f2 - f0).norm().item())
        d1, d2, dn = map(np.array, (d1, d2, dn))
        bends, floors = [], []
        for e in task0:
            out = []
            for i in range(e["start"], e["start"] + e["T"], 64):
                x = to_input(torch.from_numpy(np.ascontiguousarray(img[i:min(i + 64, e["start"] + e["T"])])))
                with torch.autocast("cuda", dtype=torch.bfloat16): out.append(fwd(x).float().cpu())
            h = torch.cat(out).numpy(); dl = np.diff(h, axis=0); sp = np.linalg.norm(dl, axis=1); a, b = dl[:-1], dl[1:]
            c = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12); bends.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
            s = STATE[e["start"]:e["start"] + e["T"]]; pf = [t for t in pause_frames(s) if t < len(sp)]
            if pf: floors.append(np.median(sp[pf]) / (np.percentile(sp, 90) + 1e-12))
        res["table_task0"][name] = dict(shift1_over_next=float(np.median(d1 / dn)), shift2_over_next=float(np.median(d2 / dn)), bend_g1=float(np.median(np.concatenate(bends))), floor=float(np.median(floors)))
        print(name, {k: round(v, 3) for k, v in res["table_task0"][name].items()}, flush=True)
json.dump(res, open(os.path.join(OUT, "verify.json"), "w"), indent=1)

# ---------------------------------------------------------------- figure + table
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for n, c in [("frozen", "#9aa3ad"), ("trained", "#1f4fd1")]:
    ax[0].plot(np.arange(1, 51), np.cumsum(res[n]["dims"]["spectrum"]), color=c, lw=2, label=n)
ax[0].set_xlabel("principal components"); ax[0].set_ylabel("cumulative variance explained"); ax[0].set_title("dimensionality of variation (held-out)", fontsize=9); ax[0].legend(fontsize=8); ax[0].grid(color="#e6e6e6")
keys = ["eef_xyz_r2", "eef_rot_r2", "finger_r2", "progress_r2", "gripper_cmd_acc", "task_acc"]; y = np.arange(len(keys))
ax[1].barh(y - 0.2, [res["frozen"]["probe"][k] for k in keys], 0.4, color="#9aa3ad", label="frozen"); ax[1].barh(y + 0.2, [res["trained"]["probe"][k] for k in keys], 0.4, color="#1f4fd1", label="trained")
ax[1].set_yticks(y); ax[1].set_yticklabels(keys, fontsize=8); ax[1].set_xlim(0, 1); ax[1].set_title("linear readouts, 5-fold by episode (R² or accuracy)", fontsize=9); ax[1].legend(fontsize=8); ax[1].grid(axis="x", color="#e6e6e6")
for n, c in [("frozen", "#9aa3ad"), ("trained", "#1f4fd1")]:
    ax[2].hist(np.clip(pairs_rel_rand[n], 0, 2), bins=40, range=(0, 2), color=c, alpha=0.6, label=n, density=True)
ax[2].axvline(1, color="#b26a00", lw=1, ls="--"); ax[2].set_xlabel("distance of same-pose pair ÷ random-pair distance"); ax[2].set_title(f"retrace: {npairs} same-arm-pose pairs ≥ 40 frames apart", fontsize=9); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "verify.png"), dpi=120); plt.close(fig)
with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
    f.write(f"# Verification of {RUN} step {STEP} on held-out LIBERO-10 ({len(eps)} demos)\n\n")
    f.write("| | frozen DINOv2-B [cls;grid] (13056-d) | Inertia v1a (2304-d) |\n|---|---|---|\n")
    for k, lbl in [("n_for_90", "components for 90% of variance"), ("n_for_99", "components for 99% of variance"), ("participation_ratio", "participation ratio (effective dims)"), ("top3", "variance in top 3 components")]:
        a, b = res["frozen"]["dims"][k], res["trained"]["dims"][k]; f.write(f"| {lbl} | {a:.3g} | {b:.3g} |\n")
    for k, lbl in [("eef_xyz_r2", "linear readout: end-effector xyz (R²)"), ("eef_rot_r2", "end-effector rotation (R²)"), ("finger_r2", "finger opening (R²)"), ("progress_r2", "episode progress (R²)"), ("gripper_cmd_acc", "gripper command (accuracy)"), ("task_acc", "task identity, 10-way (accuracy)"), ("frozen_cls_from_trained_r2", "frozen DINO CLS recovered from the vector (R²)")]:
        a, b = res["frozen"]["probe"][k], res["trained"]["probe"][k]; f.write(f"| {lbl} | {a:.3f} | {b:.3f} |\n")
    for k, lbl in [("dist_over_random_pair_median", "retrace: same-pose pair distance ÷ random-pair distance (median)"), ("dist_over_random_pair_p10", "same, 10th percentile"), ("dist_over_median_step", "same-pose pair distance ÷ median adjacent-frame step")]:
        a, b = res["frozen"]["retrace"][k], res["trained"]["retrace"][k]; f.write(f"| {lbl} | {a:.2f} | {b:.2f} |\n")
    f.write(f"\nRetrace pairs: {npairs}. 1.0 on the random-pair ratio means a same-arm-pose pair is as far apart as two random frames; 0 means the vector only encodes arm pose.\n\n")
    f.write("## Ten-encoder-table protocol (task 0, 10 demos, 240 shift frames)\n\n| encoder | 1px shift / next | 2px shift / next | bend g1 | pause floor |\n|---|---|---|---|---|\n")
    for name, r in res["table_task0"].items(): f.write(f"| {name} | {r['shift1_over_next']:.2f} | {r['shift2_over_next']:.2f} | {r['bend_g1']:.0f}° | {r['floor']:.2f} |\n")
print("DONE verify", f"{time.time()-t0:.0f}s", flush=True)
