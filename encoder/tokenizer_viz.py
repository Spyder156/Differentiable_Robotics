"""Checkup visualisation for a trained tokeniser run: every stage on held-out task-0 demos.
Stages: smoothed DINO input (A) -> mixed/enriched surface (B) -> chunk boundaries (C) -> chunk tokens -> decoded actions (D).
Outputs (per RUN): PNG figures + a Rerun recording with the input vector and the enriched vector moving live, chunk ends
marked, true vs decoded actions, and the camera. The decoded actions are teacher-forced: chunks come from the whole episode;
there is no next-chunk predictor yet.
"""
import os, json, glob, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FEAT = os.path.join(ROOT, "frozen_feats"); RUN = os.environ.get("RUN", "tok3_learned_rho10")
MODE = os.environ.get("MODE", "learned"); SEG_LEN = int(os.environ.get("SEG_LEN", "14")); RHO = float(os.environ.get("RHO", "10")); SIGMA = 4.0
OUT = os.path.join(ROOT, "tokenizer2", RUN, "viz"); os.makedirs(OUT, exist_ok=True); dev = "cuda"; D = 256; TASK = 0; NSHOW = 12
FR = os.path.join(ROOT, "frames224"); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r"); index = {e["ep"]: e for e in json.load(open(os.path.join(FR, "index.json")))}
# ---- data and the same normalisation as training
eps = []
for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))):
    z = np.load(f); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], axis=1)
    x = gaussian_filter1d(x, sigma=SIGMA, axis=0, mode="nearest")
    eps.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), x=x.astype(np.float16), act=z["actions"].astype(np.float32), state=z["state"]))
pool = [e for e in eps if e["task"] >= 10]; _perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool)); train = [pool[i] for i in _perm[n_val:]]
Xm = np.concatenate([e["x"][::7].astype(np.float32) for e in train]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3; del Xm
A_all = np.concatenate([e["act"] for e in train]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1
show = [e for e in eps if e["task"] == TASK][:NSHOW]
# ---- model (identical to tokenizer_train2.py, POS=smooth)
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(13056, D), nn.LayerNorm(D)); self.pos = nn.Linear(10, D); self.periods = torch.tensor([32.0, 64.0, 128.0, 256.0, 512.0])
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.mix = nn.TransformerEncoder(layer, 3)
        self.tok = nn.Sequential(nn.Linear(2 * D + 1, D), nn.GELU(), nn.Linear(D, D)); self.head = nn.Sequential(nn.Linear(D + 16, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))
    def surface(self, x, mask):
        t = torch.arange(x.shape[1], device=x.device).float(); ang = 2 * math.pi * t[:, None] / self.periods.to(x.device)[None]
        return self.mix(self.inp(x) + self.pos(torch.cat([torch.sin(ang), torch.cos(ang)], 1))[None], src_key_padding_mask=~mask)
    def decode_one(self, h, cuts):
        toks, idx, tau = [], [], []
        for k in range(len(cuts) - 1):
            s, t = cuts[k], cuts[k + 1]
            if t <= s: continue
            seg = h[s:t]; toks.append(torch.cat([seg.mean(0), seg[-1] - seg[0], torch.tensor([math.log(t - s)], device=h.device)])); idx += [len(toks) - 1] * (t - s); tau += [(i + 0.5) / (t - s) for i in range(t - s)]
        Z = self.tok(torch.stack(toks)); idx = torch.tensor(idx, device=h.device); tau = torch.tensor(tau, device=h.device)
        freqs = torch.arange(1, 9, device=h.device).float() * math.pi; phi = torch.cat([torch.sin(tau[:, None] * freqs), torch.cos(tau[:, None] * freqs)], 1)
        return self.head(torch.cat([Z[idx], phi], 1)), Z
model = Model().to(dev); model.load_state_dict(torch.load(os.path.join(ROOT, "tokenizer2", RUN, "model.pt"), map_location=dev)); model.eval()
def seg_costs(h):
    T = len(h); C = np.full((T, T), np.inf, np.float32)
    for i in range(T - 1):
        u = h[i:] - h[i]; n = len(u); k = np.arange(n, dtype=np.float32); uu = np.einsum("td,td->t", u, u); cum_uu = np.cumsum(uu); cum_ku = np.cumsum(k[:, None] * u, axis=0); cum_kk = np.cumsum(k * k)
        j = np.arange(1, n); alpha = 1.0 / j; cross = np.einsum("td,td->t", cum_ku[j], u[j]); C[i, i + j] = np.maximum(cum_uu[j] - 2 * alpha * cross + alpha ** 2 * cum_kk[j] * uu[j], 0)
    return C
def pl_fit(h, lam):
    T = len(h); C = seg_costs(h); best = np.full(T, np.inf); prev = np.full(T, -1); best[0] = 0.0
    for j in range(1, T):
        cand = best[:j] + C[:j, j] + lam; i = int(np.argmin(cand)); best[j] = cand[i]; prev[j] = i
    bp = [T - 1]
    while bp[-1] > 0: bp.append(int(prev[bp[-1]]))
    return bp[::-1]
def cuts_for(h_np, T):
    if MODE == "fixed": return list(range(0, T, SEG_LEN)) + ([T] if T % SEG_LEN else [])
    sig2 = float(np.median((np.diff(h_np, axis=0) ** 2).sum(1))) + 1e-9; bp = pl_fit(h_np, RHO * sig2 * 20.0); return bp[:-1] + [T]
def bend(h):
    d = np.diff(h, axis=0); a, b = d[:-1], d[1:]; return np.degrees(np.arccos(np.clip(np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12), -1, 1)))
# ---- run every stage on the 12 demos
with torch.no_grad():
    for e in show:
        X = torch.from_numpy((e["x"].astype(np.float32) - x_mean) / x_std).to(dev)[None]; M = torch.ones(1, len(e["x"]), dtype=torch.bool, device=dev)
        h = model.surface(X, M)[0]; e["h"] = h.float().cpu().numpy(); e["cuts"] = cuts_for(e["h"], len(e["x"]))
        pred, Z = model.decode_one(h, e["cuts"]); e["pred"] = pred.float().cpu().numpy() * a_std + a_mean; e["tokens"] = Z.float().cpu().numpy()
pca_in = PCA(n_components=3, random_state=0).fit(np.concatenate([e["x"].astype(np.float32) for e in show])); pca_h = PCA(n_components=3, random_state=0).fit(np.concatenate([e["h"] for e in show]))
for e in show: e["p_in"] = pca_in.transform(e["x"].astype(np.float32)); e["p_h"] = pca_h.transform(e["h"])
print(RUN, "chunks per demo:", [len(e["cuts"]) - 1 for e in show], "bend input %.1f  bend mixed %.1f" % (np.median(np.concatenate([bend(e["x"].astype(np.float32)) for e in show])), np.median(np.concatenate([bend(e["h"]) for e in show]))), flush=True)
# ---- figures
fig = plt.figure(figsize=(16, 5.4))
for k, (name, key) in enumerate([("A: smoothed DINO input", "p_in"), ("B: enriched surface after mixing", "p_h")]):
    a = fig.add_subplot(1, 2, k + 1, projection="3d")
    for n, e in enumerate(show):
        p = e[key]; a.plot(p[:, 0], p[:, 1], p[:, 2], lw=0.8, alpha=0.7, color=plt.get_cmap("tab20")(n % 20)); c = [c for c in e["cuts"][1:-1]]; a.scatter(p[c, 0], p[c, 1], p[c, 2], s=14, color="k", zorder=5)
    a.set_title(f"{name}: {NSHOW} held-out demos of task {TASK}, PCA-3; black = chunk ends ({RUN})", fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_zticks([])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage_AB_paths.png"), dpi=110); plt.close(fig)
e = show[0]; T = len(e["x"])
fig = plt.figure(figsize=(16, 5.4)); a = fig.add_subplot(1, 2, 1, projection="3d"); p = e["p_h"]
a.plot(p[:, 0], p[:, 1], p[:, 2], lw=1, color="#9aa3ad", label="enriched surface, every frame"); bp = e["cuts"][:-1] + [T - 1]
a.plot(p[bp, 0], p[bp, 1], p[bp, 2], lw=2.2, color="#e34948", marker="o", ms=5, label="straight pieces between chunk ends")
a.set_title(f"C: the straight-piece fit on ep {e['ep']} ({len(e['cuts'])-1} chunks). The red polyline is what the fit replaces the grey path with.", fontsize=9); a.legend(fontsize=8); a.set_xticks([]); a.set_yticks([]); a.set_zticks([])
a2 = fig.add_subplot(1, 2, 2); h = e["h"]; res = np.zeros(T)
for s, t in zip(e["cuts"][:-1], e["cuts"][1:]):
    for i in range(s, t): res[i] = np.linalg.norm(h[i] - (h[s] + (i - s) / max(t - 1 - s, 1) * (h[t - 1] - h[s])))
a2.plot(res, color="#1b2230", lw=1); a2.set_xlabel("frame"); a2.set_ylabel("distance of the frame from its straight piece")
for c in e["cuts"][1:-1]: a2.axvline(c, color="#e34948", lw=1)
a2.set_title("residual of the fit per frame; red = chunk ends", fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage_C_fit.png"), dpi=110); plt.close(fig)
names = ["Δx", "Δy", "Δz", "Δroll", "Δpitch", "Δyaw", "gripper"]
fig, ax = plt.subplots(7, 1, figsize=(14, 13), sharex=True)
for j in range(7):
    ax[j].plot(e["act"][:, j], color="#1b2230", lw=1.2, label="true action"); ax[j].plot(e["pred"][:, j], color="#1f4fd1", lw=1.2, alpha=0.9, label="decoded from chunk tokens"); ax[j].set_ylabel(names[j])
    for c in e["cuts"][1:-1]: ax[j].axvline(c, color="#e34948", lw=0.8, alpha=0.6)
ax[0].legend(fontsize=8); ax[-1].set_xlabel("frame"); fig.suptitle(f"D: ep {e['ep']}, actions decoded from the chunk tokens only (teacher-forced chunks), red = chunk ends", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage_D_actions.png"), dpi=100); plt.close(fig)
fig = plt.figure(figsize=(12, 5.4)); a = fig.add_subplot(1, 2, 1, projection="3d")
tp, pp = np.cumsum(e["act"][:, :3], 0), np.cumsum(e["pred"][:, :3], 0)
a.plot(tp[:, 0], tp[:, 1], tp[:, 2], color="#1b2230", lw=1.5, label="true (summed Δxyz commands)"); a.plot(pp[:, 0], pp[:, 1], pp[:, 2], color="#1f4fd1", lw=1.5, label="decoded (summed Δxyz)")
a.scatter(tp[e["cuts"][1:-1], 0], tp[e["cuts"][1:-1], 1], tp[e["cuts"][1:-1], 2], s=25, color="#e34948"); a.set_title("robot space: commanded end-effector path, true vs decoded; red = chunk ends", fontsize=9); a.legend(fontsize=8)
a = fig.add_subplot(1, 2, 2, projection="3d"); s = e["state"][:, :3]; a.plot(s[:, 0], s[:, 1], s[:, 2], color="#1b2230", lw=1.5); a.scatter(s[e["cuts"][1:-1], 0], s[e["cuts"][1:-1], 1], s[e["cuts"][1:-1], 2], s=25, color="#e34948")
a.set_title("robot space: measured end-effector position over the episode; red = chunk ends", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage_D_robot_space.png"), dpi=110); plt.close(fig)
# ---- rerun
import rerun as rr
def set_time(t): rr.set_time("frame", sequence=int(t)); rr.set_time("time_s", duration=float(t) / 10)
def log_static(path, arch): rr.log(path, arch, static=True)
rr.init(f"aktok_tokenizer_{RUN}"); RRD = os.path.join(OUT, f"checkup_{RUN}.rrd"); rr.save(RRD)
log_static("about", rr.TextDocument(f"Tokeniser checkup, run {RUN}, held-out task {TASK}.\ninput/path/<ep>: smoothed DINO vector per frame (PCA-3 of the 13056-d input), with the current frame as a moving head.\n"
    "enriched/path/<ep>: the vector after mixing (PCA-3 of the 256-d surface), moving head.\nchunk ends drawn as black points on both paths; plots/<ep>/action_j_true and _decoded (7 dims); plots/<ep>/bend_input, bend_enriched.\ncamera/<ep>: the frame. Decoded actions are teacher-forced from the whole-episode chunks."))
for e in show[:4]:
    E = index[e["ep"]]; ep = f"demo_{e['ep']:04d}"; T = len(e["x"]); cuts = [c for c in e["cuts"][1:-1]]
    for key, root, col in [("p_in", "input", (154, 163, 173)), ("p_h", "enriched", (31, 79, 209))]:
        p = e[key].astype(np.float32); log_static(f"{root}/path/{ep}", rr.LineStrips3D([p], colors=[col], radii=0.006)); log_static(f"{root}/path/{ep}/chunk_ends", rr.Points3D(p[cuts], colors=[(0, 0, 0)] * len(cuts), radii=0.022))
    b_in, b_h = bend(e["x"].astype(np.float32)), bend(e["h"])
    for t in range(T):
        set_time(t); rr.log(f"camera/{ep}", rr.Image(np.ascontiguousarray(img[E["start"] + t])).compress(jpeg_quality=85))
        rr.log(f"input/path/{ep}/head", rr.Points3D([e["p_in"][t].astype(np.float32)], colors=[(154, 163, 173)], radii=0.03)); rr.log(f"enriched/path/{ep}/head", rr.Points3D([e["p_h"][t].astype(np.float32)], colors=[(31, 79, 209)], radii=0.03))
        for j in range(7): rr.log(f"plots/{ep}/action_{j}_{names[j]}/true", rr.Scalars(float(e["act"][t, j]))); rr.log(f"plots/{ep}/action_{j}_{names[j]}/decoded", rr.Scalars(float(e["pred"][t, j])))
        if 1 <= t <= T - 2: rr.log(f"plots/{ep}/bend_input", rr.Scalars(float(b_in[t - 1]))); rr.log(f"plots/{ep}/bend_enriched", rr.Scalars(float(b_h[t - 1])))
        if t in cuts: rr.log(f"chunk_ends/{ep}", rr.TextLog(f"frame {t}: chunk ends", level="WARN"))
print("rerun saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6)); print("DONE viz", flush=True)
