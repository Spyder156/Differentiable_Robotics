"""Main line: frozen DINO summary token (CLS, 768-d), smoothed over time in the FULL feature space, then PCA-3 for display.

Two forced smoothings, both offline and bidirectional (they use frames before and after):
  gauss   Gaussian window over time, sigma frames (rounds corners)
  pl      piecewise-linear fit: choose breakpoints so that straight lines between consecutive breakpoint vectors,
          parametrised evenly in time, fit the raw path best, with a penalty per breakpoint (dynamic programme,
          exact). The breakpoints are candidate chunk boundaries; the fitted path is the smoothed path.
Per task (LIBERO-10, held-out of the encoder work but that does not matter here: frozen DINO, no training):
  bend g1 of raw / gauss / pl paths, number of segments vs penalty, breakpoint repeatability across demos (label-free),
  gripper-event side check, figures, and a Rerun recording with raw / gauss / pl paths in 3D, breakpoints, frames.
"""
import os, json, glob, time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FEAT = os.path.join(ROOT, "encoder_v1a", "features_step6000")
FIT_ON = os.environ.get("FIT_ON", "raw")   # raw | gauss4: which path the piecewise-linear fit is computed on
OUT = os.path.join(ROOT, "smooth_chunks" + ("" if FIT_ON == "raw" else "_on_" + FIT_ON)); os.makedirs(OUT, exist_ok=True)
FR = os.path.join(ROOT, "frames224"); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r"); index = {e["ep"]: e for e in json.load(open(os.path.join(FR, "index.json")))}
rng = np.random.default_rng(0); SIGMAS = [2, 4]; RHOS = [float(x) for x in os.environ.get("RHOS", "0.5,1,2,4").split(",")]; RHO_SHOW = float(os.environ.get("RHO_SHOW", "1.0")); NB = 40

def events(s, a):
    g = np.sign(a[:, 6]); fl = np.where(np.diff(g) != 0)[0] + 1; ev = []
    for f in fl:
        kind = "grasp_cmd" if g[f] > 0 else "release_cmd"; ev.append((int(f), kind))
        if kind == "grasp_cmd":
            v = np.abs(np.diff(s[f:f + 40, 6])); moved = np.where(v > 5e-4)[0]
            if len(moved):
                after = np.where(v[moved[0]:] < 5e-4)[0]
                if len(after): ev.append((int(f + moved[0] + after[0]), "contact"))
    return sorted(ev)
def bend(h):
    d = np.diff(h, axis=0); a, b = d[:-1], d[1:]
    c = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12); return np.degrees(np.arccos(np.clip(c, -1, 1)))
def seg_costs(h):
    """cost[i, j] = sum_{t=i..j} |h_t - lerp(h_i, h_j, (t-i)/(j-i))|^2 for all i < j, in O(T^2 D)."""
    T = len(h); C = np.full((T, T), np.inf)
    for i in range(T - 1):
        u = h[i:] - h[i]                               # (n, D), u_0 = 0
        n = len(u); k = np.arange(n, dtype=np.float64)
        uu = np.einsum("td,td->t", u, u); cum_uu = np.cumsum(uu)
        cum_ku = np.cumsum(k[:, None] * u, axis=0)     # (n, D)
        cum_kk = np.cumsum(k * k)
        j = np.arange(1, n); alpha = 1.0 / j            # alpha_t = (t-i)/(j-i) = k/j
        cross = np.einsum("td,td->t", cum_ku[j], u[j])  # sum_k k <u_k, u_j>
        cost = cum_uu[j] - 2 * alpha * cross + alpha ** 2 * cum_kk[j] * uu[j]
        C[i, i + j] = np.maximum(cost, 0)
    return C
def pl_fit(h, lam, C=None):
    """exact DP: minimise total segment cost + lam * (#segments - 1). returns breakpoints (frame indices incl. 0 and T-1)."""
    T = len(h); C = seg_costs(h) if C is None else C
    best = np.full(T, np.inf); prev = np.full(T, -1); best[0] = 0.0
    for j in range(1, T):
        cand = best[:j] + C[:j, j] + lam; i = int(np.argmin(cand)); best[j] = cand[i]; prev[j] = i
    bp = [T - 1]
    while bp[-1] > 0: bp.append(int(prev[bp[-1]]))
    return bp[::-1]
def pl_path(h, bp):
    out = h.copy()
    for a, b in zip(bp[:-1], bp[1:]):
        for t in range(a, b + 1): out[t] = h[a] + (t - a) / (b - a) * (h[b] - h[a])
    return out

files = sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))); t0 = time.time()
demos = []
for f in files:
    z = np.load(f); demos.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), cls=z["frozen"][:, :768].astype(np.float64), state=z["state"], act=z["actions"]))
print("episodes", len(demos), flush=True)
res = {}
for d in demos:
    h = d["cls"]; T = len(h); d["ev"] = events(d["state"], d["act"])
    d["gauss"] = {s: gaussian_filter1d(h, sigma=s, axis=0, mode="nearest") for s in SIGMAS}
    hf = h if FIT_ON == "raw" else d["gauss"][4]
    C = seg_costs(hf); d["pl"] = {}
    if FIT_ON == "raw":
        sig2 = float(np.median(((hf[1:-1] - 0.5 * (hf[:-2] + hf[2:])) ** 2).sum(1)))   # local wiggle per frame (jitter + curvature)
    else:
        sig2 = float(np.median((np.diff(hf, axis=0) ** 2).sum(1)))                       # smoothed path: one step length squared
    for rho in RHOS:
        lam = rho * sig2 * 20.0                         # a breakpoint pays off if it saves more than rho x 20 frames of that budget
        bp = pl_fit(hf, lam, C); d["pl"][rho] = dict(bp=bp, path=pl_path(hf, bp), lam=lam)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; d["arc"] = arc / arc[-1]
print("fits done %.0fs" % (time.time() - t0), flush=True)

# ---- metrics per task
for task in sorted({d["task"] for d in demos}):
    dd = [d for d in demos if d["task"] == task]; r = {}
    r["bend_raw"] = float(np.median(np.concatenate([bend(d["cls"]) for d in dd])))
    for s in SIGMAS: r[f"bend_gauss{s}"] = float(np.median(np.concatenate([bend(d["gauss"][s]) for d in dd])))
    for rho in RHOS:
        nseg = [len(d["pl"][rho]["bp"]) - 1 for d in dd]
        pos = [float(d["arc"][b]) for d in dd for b in d["pl"][rho]["bp"][1:-1]]
        hist = np.histogram(pos, bins=NB, range=(0, 1))[0] if pos else np.zeros(NB)
        null = np.array([np.histogram(rng.uniform(0, 1, max(len(pos), 1)), bins=NB, range=(0, 1))[0].max() for _ in range(200)])
        hit, hitr = [], []
        for d in dd:
            evf = [t for t, k in d["ev"]]; bp = d["pl"][rho]["bp"][1:-1]
            if evf and bp:
                hit.append(np.mean([min(abs(b - f) for b in bp) <= 4 for f in evf]))
                hitr.append(np.mean([np.mean([min(abs(b - f) for b in rng.choice(np.arange(1, len(d["cls"]) - 1), len(bp), replace=False)) <= 4 for f in evf]) for _ in range(20)]))
        r[f"pl_rho{rho}"] = dict(segments_median=float(np.median(nseg)), segments_p10=float(np.percentile(nseg, 10)), segments_p90=float(np.percentile(nseg, 90)),
                                 repeat=float(hist.max() / np.percentile(null, 95)), event_hit=float(np.mean(hit)) if hit else None, event_hit_random=float(np.mean(hitr)) if hitr else None,
                                 bend_pl=float(np.median(np.concatenate([bend(d["pl"][rho]["path"]) for d in dd]))))
    res[f"task{task}"] = r
    print(f"task {task} ({len(dd)} demos): bend raw {r['bend_raw']:.0f}  gauss2 {r['bend_gauss2']:.0f}  gauss4 {r['bend_gauss4']:.0f}   " + "  ".join(f"rho{rho}: {r[f'pl_rho{rho}']['segments_median']:.0f} seg, repeat {r[f'pl_rho{rho}']['repeat']:.2f}, hit {r[f'pl_rho{rho}']['event_hit']:.2f}/{r[f'pl_rho{rho}']['event_hit_random']:.2f}" for rho in RHOS), flush=True)
json.dump(res, open(os.path.join(OUT, "smooth_chunks.json"), "w"), indent=1)

# ---- figures for task 0
EVC = {"grasp_cmd": "#e34948", "release_cmd": "#2a78d6", "contact": "#eda100"}
dd = [d for d in demos if d["task"] == 0]; show = dd[:12]
pca = PCA(n_components=3, random_state=0).fit(np.concatenate([d["gauss"][4] for d in dd]))   # basis fit on the smoothed vectors of all demos of the task
fig = plt.figure(figsize=(18, 5.6))
for k, (name, get) in enumerate([("raw DINO CLS", lambda d: d["cls"]), ("gauss σ=4, smoothed in 768-d", lambda d: d["gauss"][4]), (f"piecewise-linear fit, ρ={RHO_SHOW}", lambda d: d["pl"][RHO_SHOW]["path"])]):
    a = fig.add_subplot(1, 3, k + 1, projection="3d")
    for n, d in enumerate(show):
        p = pca.transform(get(d)); a.plot(p[:, 0], p[:, 1], p[:, 2], lw=0.8, alpha=0.7, color=plt.get_cmap("tab20")(n % 20))
        if k == 2:
            bp = d["pl"][RHO_SHOW]["bp"]; a.scatter(p[bp, 0], p[bp, 1], p[bp, 2], s=14, color="k", zorder=5)
    a.set_title(f"{name}: 12 demos of task 0, PCA-3 fit on smoothed vectors", fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_zticks([])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "task0_paths3d.png"), dpi=110); plt.close(fig)
d = dd[0]; fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for a_, (name, h) in zip(ax, [("raw", d["cls"]), ("gauss σ=4", d["gauss"][4]), (f"piecewise-linear ρ={RHO_SHOW}", d["pl"][RHO_SHOW]["path"])]):
    a_.plot(bend(h), color="#1b2230", lw=1); a_.set_ylim(0, 180); a_.set_ylabel(f"{name}\nbend (deg)")
    for t, k in d["ev"]: a_.axvline(t, color=EVC[k], lw=0.8, ls="--", alpha=.7)
for b in d["pl"][RHO_SHOW]["bp"][1:-1]: ax[2].axvline(b, color="k", lw=1.2, alpha=.8)
ax[-1].set_xlabel("frame"); fig.suptitle(f"ep {d['ep']}: bend per frame; black lines = fitted breakpoints; dashed = gripper events (reference)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "task0_bend.png"), dpi=100); plt.close(fig)
fig, ax = plt.subplots(1, len(RHOS), figsize=(4.2 * len(RHOS), 3.4), sharey=True)
for i, rho in enumerate(RHOS):
    pos = [float(d["arc"][b]) for d in dd for b in d["pl"][rho]["bp"][1:-1]]
    ax[i].hist(pos, bins=NB, range=(0, 1), color="#1b2230"); r = res["task0"][f"pl_rho{rho}"]
    ax[i].set_title(f"ρ={rho}: {r['segments_median']:.0f} segments/demo, repeat {r['repeat']:.2f}", fontsize=9); ax[i].set_xlabel("breakpoint position along the arc")
fig.suptitle(f"where the fitted breakpoints fall, pooled over the {len(dd)} demos of task 0", fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(OUT, "task0_breakpoints.png"), dpi=100); plt.close(fig)

# ---- rerun
import rerun as rr
def set_time(t):
    try: rr.set_time("frame", sequence=int(t)); rr.set_time("time_s", duration=float(t) / 10)
    except Exception: rr.set_time_sequence("frame", int(t))
def log_static(path, arch):
    try: rr.log(path, arch, static=True)
    except TypeError: rr.log(path, arch, timeless=True)
def scalar(path, v):
    try: rr.log(path, rr.Scalars(float(v)))
    except AttributeError: rr.log(path, rr.Scalar(float(v)))
rr.init("aktok_smooth_chunks"); RRD = os.path.join(OUT, f"smooth_chunks_task0_{FIT_ON}.rrd"); rr.save(RRD)
log_static("about", rr.TextDocument("Frozen DINOv2-B CLS (768-d) on LIBERO-10 task 0, smoothed in the full 768-d space, then PCA-3 (basis fit on the smoothed vectors).\n"
    "Entity roots: raw/, gauss4/, pl/ each with path/demo_<ep> + head; pl/breakpoints/demo_<ep> = fitted breakpoints; plots/demo_<ep>/bend_{raw,gauss4,pl}; camera/demo_<ep>; events/demo_<ep> (gripper, reference only)."))
COL = {"raw": (154, 163, 173), "gauss4": (31, 79, 209), "pl": (227, 73, 72)}
for d in dd[:4]:
    e = index[d["ep"]]; ep = f"demo_{d['ep']:04d}"; T = len(d["cls"])
    paths = {"raw": pca.transform(d["cls"]).astype(np.float32), "gauss4": pca.transform(d["gauss"][4]).astype(np.float32), "pl": pca.transform(d["pl"][RHO_SHOW]["path"]).astype(np.float32)}
    for k, p in paths.items(): log_static(f"{k}/path/{ep}", rr.LineStrips3D([p], colors=[COL[k]], radii=0.006))
    bp = d["pl"][RHO_SHOW]["bp"]; log_static(f"pl/breakpoints/{ep}", rr.Points3D(paths["pl"][bp], colors=[(0, 0, 0)] * len(bp), radii=0.025))
    series = {"raw": bend(d["cls"]), "gauss4": bend(d["gauss"][4]), "pl": bend(d["pl"][RHO_SHOW]["path"])}
    evmap = {}
    for t, k in d["ev"]: evmap.setdefault(t, []).append(k)
    for t in range(T):
        set_time(t); rr.log(f"camera/{ep}", rr.Image(np.ascontiguousarray(img[e["start"] + t])).compress(jpeg_quality=85))
        for k, p in paths.items(): rr.log(f"{k}/path/{ep}/head", rr.Points3D([p[t]], colors=[COL[k]], radii=0.03))
        if 1 <= t <= T - 2:
            for k in series: scalar(f"plots/{ep}/bend_{k}", series[k][t - 1])
        for k in evmap.get(t, []): rr.log(f"events/{ep}", rr.TextLog(f"frame {t}: {k}", level="INFO"))
        if t in bp[1:-1]: rr.log(f"pl/breakpoints/{ep}/log", rr.TextLog(f"frame {t}: breakpoint", level="WARN"))
print("rerun saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6)); print("DONE smooth", flush=True)
