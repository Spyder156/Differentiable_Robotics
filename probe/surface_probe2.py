"""Surface probe v2 on one LIBERO task, third-person camera only, no training, no smoothing.

Per-frame vectors (saved to npz per demo):
  cls        DINOv2-B CLS at 448px                                  768
  cls_pca20  cls projected to its top-20 PCA directions (fit on all frames of the task)
  centres    K soft patch-cluster centres (x, y, mass)                K*3
  pixels     the frame downsampled to 32x32 RGB, flattened, 0..1     3072   (pixel control)
  pixels_pca20
Geometry per demo, per vector:
  speed_t     = |h_{t+1} - h_t|
  bend_g(t)   = angle( h_t - h_{t-g},  h_{t+g} - h_t )   degrees, gaps g = 1, 3, 5, 10
  curv_g(t)   = bend_g(t) / arc length from t-g to t+g    degrees per unit path length
Label-free repeatability: top-8 bend peaks per demo, placed on normalised time and normalised arc length,
pooled over all demos; max histogram bin vs the 95th percentile of random placement.
Rerun: camera + centres, self-similarity matrix T x T with a moving cursor, frame x dimension heatmap with a
moving cursor, PCA-3 paths with head, speed/bend/curvature series, events, peak-density bar charts.
"""
import os, io, json, time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); TASK = int(os.environ.get("AKTOK_TASK", "0"))
FPS = 10; K = 12; N_RR = 6; GAPS = [1, 3, 5, 10]; NPK = 8; W_EV = 4
OUT = os.path.join(ROOT, "surface2", f"task{TASK:02d}"); EMB = os.path.join(OUT, "emb"); os.makedirs(EMB, exist_ok=True)
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ data
DATA = os.path.join(ROOT, "data", "libero_task")
from huggingface_hub import hf_hub_download
REPO = "physical-intelligence/libero"
for f in ["meta/tasks.jsonl", "meta/episodes.jsonl"]: hf_hub_download(REPO, f, repo_type="dataset", local_dir=DATA)
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(DATA, "meta/tasks.jsonl"))}
episodes = [json.loads(l) for l in open(os.path.join(DATA, "meta/episodes.jsonl"))]
task_name = tasks[TASK]; eps_idx = [e["episode_index"] for e in episodes if e["tasks"][0] == task_name]
files = [hf_hub_download(REPO, f"data/chunk-{ei // 1000:03d}/episode_{ei:06d}.parquet", repo_type="dataset", local_dir=DATA) for ei in eps_idx]
print(f"task {TASK}: {task_name!r}: {len(files)} demos", flush=True)
def load(f):
    d = pq.read_table(f).to_pandas()
    imgs = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")) for c in d["image"].tolist()])
    return dict(ep=int(d["episode_index"].iloc[0]), img=imgs, state=np.stack(d["state"].to_numpy()).astype(np.float32),
                act=np.stack(d["actions"].to_numpy()).astype(np.float32))

# ------------------------------------------------------------------ DINO
import torch
from transformers import AutoModel
model = AutoModel.from_pretrained("facebook/dinov2-base").eval().cuda()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
RES, G = 448, 32
@torch.no_grad()
def dino(imgs, bs=24):
    cls, patches = [], []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack([np.asarray(Image.fromarray(im).resize((RES, RES), Image.BICUBIC)) for im in imgs[i:i + bs]]))
        x = ((x.permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16): h = model(pixel_values=x).last_hidden_state.float()
        cls.append(h[:, 0].cpu()); patches.append(h[:, 1:].cpu())
    return torch.cat(cls).numpy(), torch.cat(patches).numpy()
demos = []; t0 = time.time()
for n, f in enumerate(files):
    d = load(f); d["cls"], P = dino(d["img"]); d["patches"] = P.astype(np.float16)
    d["pixels"] = np.stack([np.asarray(Image.fromarray(im).resize((32, 32), Image.BILINEAR)) for im in d["img"]])  # (T,32,32,3) uint8
    demos.append(d); print(f"[{n+1}/{len(files)}] ep {d['ep']} T={len(d['img'])}  {time.time()-t0:.0f}s", flush=True)
demos.sort(key=lambda d: d["ep"])

# ------------------------------------------------------------------ soft patch-cluster centres
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
sample = np.concatenate([d["patches"][::5].reshape(-1, 768).astype(np.float32) for d in demos])
sample = sample[rng.choice(len(sample), size=min(150_000, len(sample)), replace=False)]
pca64 = PCA(n_components=64, random_state=0).fit(sample)
km = MiniBatchKMeans(n_clusters=K, random_state=0, batch_size=4096, n_init=3).fit(pca64.transform(sample))
C = km.cluster_centers_
gy, gx = np.meshgrid(np.arange(G), np.arange(G), indexing="ij"); gx = (gx.reshape(-1) + 0.5) / G; gy = (gy.reshape(-1) + 0.5) / G
tau = None
for d in demos:
    T = len(d["img"]); cen = np.zeros((T, K, 3), np.float32)
    for t in range(T):
        z = pca64.transform(d["patches"][t].astype(np.float32))
        d2 = ((z[:, None, :] - C[None]) ** 2).sum(-1)                      # (1024, K)
        if tau is None: tau = np.median(d2.min(1))
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / tau); w /= w.sum(1, keepdims=True)   # soft assignment per patch
        m = w.sum(0) + 1e-9
        cen[t, :, 0] = (w * gx[:, None]).sum(0) / m; cen[t, :, 1] = (w * gy[:, None]).sum(0) / m; cen[t, :, 2] = m / len(w)
    d["centres"] = cen
    d["patch4"] = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(d["patches"].astype(np.float32)).reshape(T, G, G, 768).permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1).reshape(T, 16, 768).numpy().astype(np.float16)
    del d["patches"]
print("soft centres done, tau %.2f" % tau, flush=True)

# ------------------------------------------------------------------ representations
def flat_pix(d): return d["pixels"].reshape(len(d["pixels"]), -1).astype(np.float64) / 255.0
pca_cls = PCA(n_components=20, random_state=0).fit(np.concatenate([d["cls"] for d in demos]))
pca_pix = PCA(n_components=20, random_state=0).fit(np.concatenate([flat_pix(d) for d in demos]))
print("PCA-20 var explained: cls %.2f  pixels %.2f" % (pca_cls.explained_variance_ratio_.sum(), pca_pix.explained_variance_ratio_.sum()), flush=True)
REPS = ["cls", "cls_pca20", "centres", "pixels", "pixels_pca20"]
def rep(d, r):
    if r == "cls": return d["cls"].astype(np.float64)
    if r == "cls_pca20": return pca_cls.transform(d["cls"]).astype(np.float64)
    if r == "centres": return d["centres"].reshape(len(d["centres"]), -1).astype(np.float64)
    if r == "pixels": return flat_pix(d)
    if r == "pixels_pca20": return pca_pix.transform(flat_pix(d))
for d in demos:
    np.savez_compressed(os.path.join(EMB, f"episode_{d['ep']:06d}.npz"), cls=d["cls"].astype(np.float16), patch4=d["patch4"], centres=d["centres"],
                        pixels32=d["pixels"], state=d["state"], actions=d["act"], episode_index=d["ep"], task_index=TASK)

# ------------------------------------------------------------------ geometry
def geometry(h):
    T = len(h); out = {}
    dl = np.diff(h, axis=0); sp = np.linalg.norm(dl, axis=1)
    out["speed"] = np.r_[sp, np.nan]
    arc = np.r_[0, np.cumsum(sp)]                                   # arc length up to frame t
    for g in GAPS:
        bend = np.full(T, np.nan); curv = np.full(T, np.nan)
        if T > 2 * g:
            a = h[g:-g] - h[:-2 * g]; b = h[2 * g:] - h[g:-g]
            cosang = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            bend[g:-g] = ang; curv[g:-g] = ang / (arc[2 * g:] - arc[:-2 * g] + 1e-12)
        out[f"bend_g{g}"] = bend; out[f"curv_g{g}"] = curv
    out["arc_norm"] = arc / (arc[-1] + 1e-12)
    return out
def events(d):
    g = np.sign(d["act"][:, 6]); fl = np.where(np.diff(g) != 0)[0] + 1; ev = []; fing = d["state"][:, 6]
    for f in fl:
        kind = "grasp_cmd" if g[f] > 0 else "release_cmd"; ev.append((int(f), kind))
        if kind == "grasp_cmd":
            v = np.abs(np.diff(fing[f:f + 40])); moved = np.where(v > 5e-4)[0]
            if len(moved):
                after = np.where(v[moved[0]:] < 5e-4)[0]
                if len(after): ev.append((int(f + moved[0] + after[0]), "contact"))
    return sorted(ev)
for d in demos:
    d["events"] = events(d); d["geo"] = {r: geometry(rep(d, r)) for r in REPS}
def peaks(x, k, min_dist=5):
    x = np.nan_to_num(x, nan=-1); order = np.argsort(-x); out = []
    for i in order:
        if x[i] < 0: break
        if all(abs(i - j) >= min_dist for j in out): out.append(int(i))
        if len(out) >= k: break
    return out

# ------------------------------------------------------------------ stats: shape of the bend distribution, repeatability, pixel control, event side-check
stats = {}
NB = 40
for r in REPS:
    stats[r] = {}
    for g in GAPS:
        allb = np.concatenate([d["geo"][r][f"bend_g{g}"] for d in demos]); allb = allb[~np.isnan(allb)]
        pos_t, pos_a = [], []
        for d in demos:
            T = len(d["img"]); pk = peaks(d["geo"][r][f"bend_g{g}"], NPK)
            pos_t += [p / (T - 1) for p in pk]; pos_a += [float(d["geo"][r]["arc_norm"][p]) for p in pk]
        ht = np.histogram(pos_t, bins=NB, range=(0, 1))[0]; ha = np.histogram(pos_a, bins=NB, range=(0, 1))[0]
        null = np.array([np.histogram(rng.uniform(0, 1, size=len(pos_t)), bins=NB, range=(0, 1))[0].max() for _ in range(300)])
        # event side-check (secondary): fraction of events within W_EV frames of one of the demo's NPK peaks, vs random
        hit, hit_r = [], []
        for d in demos:
            evf = [t for t, k in d["events"]]; T = len(d["img"])
            if not evf: continue
            pk = peaks(d["geo"][r][f"bend_g{g}"], NPK)
            if pk: hit.append(np.mean([min(abs(p - f) for p in pk) <= W_EV for f in evf]))
            hit_r.append(np.mean([np.mean([min(abs(p - f) for p in rng.choice(np.arange(g, T - g), NPK, replace=False)) <= W_EV for f in evf]) for _ in range(30)]))
        stats[r][f"g{g}"] = dict(median_bend=float(np.median(allb)), p10=float(np.percentile(allb, 10)), p90=float(np.percentile(allb, 90)),
                               frac_below_30=float((allb < 30).mean()), frac_above_90=float((allb > 90).mean()),
                               repeat_time=float(ht.max() / np.percentile(null, 95)), repeat_arc=float(ha.max() / np.percentile(null, 95)),
                               hist_time=ht.tolist(), hist_arc=ha.tolist(), null95=float(np.percentile(null, 95)),
                               event_hit=float(np.mean(hit)) if hit else None, event_hit_random=float(np.mean(hit_r)) if hit_r else None)
        s = stats[r][f"g{g}"]
        print(f"{r:13s} g={g:2d}  bend median {s['median_bend']:6.1f}  p10 {s['p10']:5.1f}  p90 {s['p90']:6.1f}  <30deg {s['frac_below_30']:.2f}  >90deg {s['frac_above_90']:.2f}  "
              f"repeat(time) {s['repeat_time']:.2f}  repeat(arc) {s['repeat_arc']:.2f}  event hit {s['event_hit']:.2f}/{s['event_hit_random']:.2f}", flush=True)
json.dump(dict(task=TASK, task_name=task_name, n_demos=len(demos), pca20_var=dict(cls=float(pca_cls.explained_variance_ratio_.sum()), pixels=float(pca_pix.explained_variance_ratio_.sum())), stats=stats),
          open(os.path.join(OUT, "stats.json"), "w"), indent=1)

# ------------------------------------------------------------------ figures
EVC = {"grasp_cmd": "#e34948", "release_cmd": "#2a78d6", "contact": "#eda100"}
d0 = demos[0]
for r in REPS:
    fig, ax = plt.subplots(len(GAPS) + 1, 1, figsize=(14, 11), sharex=True)
    ax[0].plot(d0["geo"][r]["speed"], color="#0b7285", lw=1); ax[0].set_ylabel("speed")
    for i, g in enumerate(GAPS):
        a = ax[i + 1]; a.plot(d0["geo"][r][f"bend_g{g}"], color="#1b2230", lw=1); a.set_ylabel(f"bend g={g}\n(deg)"); a.set_ylim(0, 180)
        a2 = a.twinx(); a2.plot(d0["geo"][r][f"curv_g{g}"], color="#e34948", lw=0.8, alpha=.7); a2.set_ylabel("curv/arc", color="#e34948")
        for t, k in d0["events"]: a.axvline(t, color=EVC[k], lw=0.8, ls="--", alpha=.6)
    ax[-1].set_xlabel("frame"); fig.suptitle(f"ep {d0['ep']} · {r}: bend at gaps 1/3/5/10 (black) and curvature per arc length (red); dashed = gripper events, reference only", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"gaps_{r}_ep{d0['ep']:04d}.png"), dpi=100); plt.close(fig)

fig, ax = plt.subplots(len(GAPS), len(REPS), figsize=(4 * len(REPS), 2.6 * len(GAPS)), sharex=True, sharey=False)
for j, r in enumerate(REPS):
    for i, g in enumerate(GAPS):
        s = stats[r][f"g{g}"]; a = ax[i, j]
        a.bar(np.arange(NB) / NB, s["hist_arc"], width=1 / NB, color="#1b2230", align="edge", label="peaks (arc position)")
        a.axhline(s["null95"], color="#e34948", lw=1, ls="--", label="95% of random")
        if i == 0: a.set_title(r, fontsize=9)
        if j == 0: a.set_ylabel(f"g={g}\npeak count")
        a.text(0.02, 0.9, f"repeat {s['repeat_arc']:.2f}", transform=a.transAxes, fontsize=8)
ax[0, 0].legend(fontsize=7); ax[-1, 0].set_xlabel("normalised arc length")
fig.suptitle(f"label-free repeatability: top-{NPK} bend peaks of all {len(demos)} demos, pooled by position along the arc", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "repeatability.png"), dpi=100); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
for r in REPS:
    ax[0].plot(GAPS, [stats[r][f"g{g}"]["median_bend"] for g in GAPS], marker="o", label=r)
    ax[1].plot(GAPS, [stats[r][f"g{g}"]["repeat_arc"] for g in GAPS], marker="o", label=r)
ax[0].set_xlabel("gap (frames)"); ax[0].set_ylabel("median bend (deg)"); ax[0].set_title("how much the path turns per gap, all frames"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("gap (frames)"); ax[1].set_ylabel("max bin / random 95%"); ax[1].axhline(1, color="#999", lw=1); ax[1].set_title("repeatability of peak positions across demos"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "summary_gaps.png"), dpi=110); plt.close(fig)

def ssm(h):
    D = np.sqrt(((h[:, None, :] - h[None, :, :]) ** 2).sum(-1)); return D
def to_rgb(M, cmap="viridis", lo=None, hi=None):
    lo = np.nanpercentile(M, 1) if lo is None else lo; hi = np.nanpercentile(M, 99) if hi is None else hi
    return (plt.get_cmap(cmap)((np.clip(M, lo, hi) - lo) / (hi - lo + 1e-12))[..., :3] * 255).astype(np.uint8)
def dim_heat(h, nd=96):
    z = (h - h.mean(0)) / (h.std(0) + 1e-9); order = np.argsort(-h.std(0))[:nd]; return z[:, order].T   # (nd, T)
fig, ax = plt.subplots(2, len(REPS), figsize=(4 * len(REPS), 7.5))
for j, r in enumerate(REPS):
    h = rep(d0, r); ax[0, j].imshow(ssm(h), cmap="viridis"); ax[0, j].set_title(f"{r}: self-similarity", fontsize=9)
    for t, k in d0["events"]: ax[0, j].axvline(t, color=EVC[k], lw=0.6, ls="--"); ax[0, j].axhline(t, color=EVC[k], lw=0.6, ls="--")
    ax[1, j].imshow(dim_heat(h), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto"); ax[1, j].set_title(f"{r}: top dims x frames (z-scored)", fontsize=9)
    for t, k in d0["events"]: ax[1, j].axvline(t, color=EVC[k], lw=0.6, ls="--")
fig.suptitle(f"ep {d0['ep']}: distance between every pair of frames (top), which dimensions move when (bottom)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, f"ssm_dims_ep{d0['ep']:04d}.png"), dpi=100); plt.close(fig)

# ------------------------------------------------------------------ rerun
import rerun as rr
def set_time(t):
    try: rr.set_time("frame", sequence=int(t)); rr.set_time("time_s", duration=float(t) / FPS)
    except Exception: rr.set_time_sequence("frame", int(t)); rr.set_time_seconds("time_s", float(t) / FPS)
def log_static(path, arch):
    try: rr.log(path, arch, static=True)
    except TypeError: rr.log(path, arch, timeless=True)
def scalar(path, v):
    try: rr.log(path, rr.Scalars(float(v)))
    except AttributeError: rr.log(path, rr.Scalar(float(v)))
def series_style(path, color, name):
    try: log_static(path, rr.SeriesLines(colors=[color], names=[name], widths=[1.5]))
    except Exception:
        try: log_static(path, rr.SeriesLine(color=color, name=name, width=1.5))
        except Exception: pass
rr.init("aktok_surface_probe2"); RRD = os.path.join(OUT, f"surface2_task{TASK:02d}.rrd"); rr.save(RRD)
CC = (plt.get_cmap("tab20")(np.arange(K))[:, :3] * 255).astype(np.uint8)
REPC = {"cls": (27, 34, 48), "cls_pca20": (11, 114, 133), "centres": (227, 73, 72), "pixels": (154, 163, 173), "pixels_pca20": (237, 161, 0)}
bases = {r: PCA(n_components=3, random_state=0).fit(np.concatenate([rep(d, r) for d in demos])) for r in REPS}
log_static("about", rr.TextDocument(
    f"LIBERO task {TASK}: {task_name}\n{len(demos)} demos, third-person camera, frozen DINOv2-B at 448px, no smoothing.\n"
    f"Vectors: cls (768), cls_pca20, centres (12 soft patch clusters x,y,mass), pixels (32x32 RGB), pixels_pca20 (control).\n"
    "speed = |h(t+1)-h(t)|; bend_gN = angle between the step N frames back and the step N frames ahead; curv_gN = bend per arc length.\n"
    "Per demo: camera (+soft centres), ssm/<vec> = distance between every pair of frames with a cursor at (t,t), dims/<vec> = top-96 dimensions x frames z-scored with a time cursor,\n"
    "path/<vec> = shared PCA-3 path with head, plots/*, events (gripper flips and derived contact, reference only, not a requirement).\n"
    "all/peakdensity/<vec>/gN = where the top-8 bend peaks of every demo fall along the normalised arc, pooled."))
for r in REPS:
    for g in GAPS:
        try: log_static(f"all/peakdensity/{r}/g{g}", rr.BarChart(np.array(stats[r][f"g{g}"]["hist_arc"], np.float32), color=REPC[r]))
        except Exception: log_static(f"all/peakdensity/{r}/g{g}", rr.BarChart(np.array(stats[r][f"g{g}"]["hist_arc"], np.float32)))
    for n, d in enumerate(demos):
        c = (np.array(plt.get_cmap("tab20")(n % 20)[:3]) * 255).astype(np.uint8)
        log_static(f"all/paths/{r}/demo_{d['ep']:04d}", rr.LineStrips3D([bases[r].transform(rep(d, r)).astype(np.float32)], colors=[c], radii=0.004))
for d in demos[:N_RR]:
    root = f"demo_{d['ep']:04d}"; T = len(d["img"]); p3 = {r: bases[r].transform(rep(d, r)).astype(np.float32) for r in REPS}
    for r in REPS:
        h = rep(d, r)
        log_static(f"{root}/ssm/{r}", rr.Image(to_rgb(ssm(h))))
        log_static(f"{root}/dims/{r}", rr.Image(to_rgb(dim_heat(h), cmap="RdBu_r", lo=-3, hi=3)))
        log_static(f"{root}/path/{r}", rr.LineStrips3D([p3[r]], colors=[REPC[r]], radii=0.006))
        evp = [p3[r][t] for t, k in d["events"]]; evc = [tuple(int(v * 255) for v in matplotlib.colors.to_rgb(EVC[k])) for t, k in d["events"]]
        if evp: log_static(f"{root}/path/{r}/events", rr.Points3D(np.array(evp, np.float32), colors=evc, radii=0.02))
        series_style(f"{root}/plots/speed/{r}", REPC[r], f"speed {r}")
        for g in GAPS: series_style(f"{root}/plots/bend_g{g}/{r}", REPC[r], f"bend g{g} {r}"); series_style(f"{root}/plots/curv_g{g}/{r}", REPC[r], f"curv g{g} {r}")
    series_style(f"{root}/plots/gripper/command", (27, 34, 48), "gripper command"); series_style(f"{root}/plots/gripper/finger", (11, 114, 133), "finger position x25")
    evmap = {}
    for t, k in d["events"]: evmap.setdefault(t, []).append(k)
    for t in range(T):
        set_time(t)
        rr.log(f"{root}/camera", rr.Image(d["img"][t]).compress(jpeg_quality=85))
        cen = d["centres"][t]; rr.log(f"{root}/camera/centres", rr.Points2D(cen[:, :2] * 256, colors=CC, radii=2 + 30 * cen[:, 2]))
        for r in REPS:
            rr.log(f"{root}/ssm/{r}/cursor", rr.Points2D([[t, t]], colors=[(255, 255, 255)], radii=3))
            rr.log(f"{root}/dims/{r}/cursor", rr.LineStrips2D([[[t, 0], [t, 95]]], colors=[(255, 255, 255)], radii=0.6))
            rr.log(f"{root}/path/{r}/head", rr.Points3D([p3[r][t]], colors=[REPC[r]], radii=0.03))
            geo = d["geo"][r]
            if not np.isnan(geo["speed"][t]): scalar(f"{root}/plots/speed/{r}", geo["speed"][t])
            for g in GAPS:
                if not np.isnan(geo[f"bend_g{g}"][t]): scalar(f"{root}/plots/bend_g{g}/{r}", geo[f"bend_g{g}"][t]); scalar(f"{root}/plots/curv_g{g}/{r}", geo[f"curv_g{g}"][t])
        scalar(f"{root}/plots/gripper/command", d["act"][t, 6]); scalar(f"{root}/plots/gripper/finger", d["state"][t, 6] * 25)
        for k in evmap.get(t, []): rr.log(f"{root}/events", rr.TextLog(f"frame {t}: {k}", level="INFO"))
    for r in REPS:
        for g in GAPS:
            for p in peaks(d["geo"][r][f"bend_g{g}"], NPK):
                set_time(p); rr.log(f"{root}/peaks/{r}/g{g}", rr.TextLog(f"{r} g{g}: bend peak {d['geo'][r][f'bend_g{g}'][p]:.0f} deg at frame {p}", level="WARN"))
print("rerun saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6), flush=True)

with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
    f.write(f"# Surface probe v2, LIBERO task {TASK}: {task_name}\n\n{len(demos)} demos. Bend at gaps 1/3/5/10 frames, no smoothing. PCA-20 explains cls {pca_cls.explained_variance_ratio_.sum():.2f}, pixels {pca_pix.explained_variance_ratio_.sum():.2f} of variance.\n\n")
    f.write("| vector | gap | median bend | p10 | p90 | frames <30° | frames >90° | repeat (arc) | repeat (time) | event hit / random (side check) |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for r in REPS:
        for g in GAPS:
            s = stats[r][f"g{g}"]; f.write(f"| {r} | {g} | {s['median_bend']:.0f}° | {s['p10']:.0f}° | {s['p90']:.0f}° | {s['frac_below_30']:.2f} | {s['frac_above_90']:.2f} | {s['repeat_arc']:.2f} | {s['repeat_time']:.2f} | {s['event_hit']:.2f} / {s['event_hit_random']:.2f} |\n")
    f.write("\nrepeat = tallest bin of the pooled peak-position histogram divided by the 95th percentile of the same statistic for randomly placed peaks; >1 means the peaks pile up at the same places across demos.\n")
print("DONE", flush=True)
