"""No-training check of step A+C on one LIBERO task: does the frozen-DINO surface bend where things happen?

Per frame (third-person camera only, 256x256 upsampled to 448 for a 32x32 DINO patch grid), three vectors:
  cls      DINOv2-B CLS token                                   (768)
  centres  per global patch-cluster: soft centre (x,y) + mass    (K*3), clusters fit once on this task's patches
  combined cls and centres, each block scaled by its mean step norm
Surface geometry per demo, NO smoothing:
  speed_t = |h_{t+1} - h_t|                       how far the embedding moves per frame
  bend_t  = angle(h_t - h_{t-1}, h_{t+1} - h_t)   degrees, how sharply the path turns at frame t
Events from the demo files (the HF dataset has no simulator contact log; contact is derived):
  grasp_cmd / release_cmd  gripper command sign flips (-1 open, +1 close)
  contact                  first frame after a close command where the fingers stop moving (stalled on the object)
  eef_pause                local minima of end-effector speed below its 25th percentile
Outputs: PNG figures, stats JSON/MD, and a Rerun .rrd with frames, cluster centres, 3D paths, series and events.
"""
import os, io, json, glob, time, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok")
TASK = int(os.environ.get("AKTOK_TASK", "0"))
FPS = 10
K = 12            # patch clusters
N_RR = 6          # demos logged to rerun with images
W_EV = 4          # frames: event window for stats
OUT = os.path.join(ROOT, "surface", f"task{TASK:02d}")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ data
DATA = os.path.join(ROOT, "data", "libero_task")
from huggingface_hub import hf_hub_download
REPO = "physical-intelligence/libero"
for f in ["meta/tasks.jsonl", "meta/episodes.jsonl"]:
    hf_hub_download(REPO, f, repo_type="dataset", local_dir=DATA)
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(DATA, "meta/tasks.jsonl"))}
episodes = [json.loads(l) for l in open(os.path.join(DATA, "meta/episodes.jsonl"))]
task_name = tasks[TASK]
eps_idx = [e["episode_index"] for e in episodes if e["tasks"][0] == task_name]
print(f"task {TASK}: {task_name!r}: {len(eps_idx)} demos", flush=True)
files = []
for ei in eps_idx:
    rel = f"data/chunk-{ei // 1000:03d}/episode_{ei:06d}.parquet"
    files.append(hf_hub_download(REPO, rel, repo_type="dataset", local_dir=DATA))
print("downloaded", len(files), flush=True)

def load(f):
    d = pq.read_table(f).to_pandas()
    imgs = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")) for c in d["image"].tolist()])  # (T,256,256,3)
    return dict(ep=int(d["episode_index"].iloc[0]), img=imgs, state=np.stack(d["state"].to_numpy()).astype(np.float32),
                act=np.stack(d["actions"].to_numpy()).astype(np.float32), ts=d["timestamp"].to_numpy().astype(np.float32))

# ------------------------------------------------------------------ DINO
import torch
from transformers import AutoModel
model = AutoModel.from_pretrained("facebook/dinov2-base").eval().cuda()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
RES, G = 448, 32   # 448/14 = 32 patches per side

@torch.no_grad()
def dino(imgs, bs=24):
    cls, patches = [], []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack([np.asarray(Image.fromarray(im).resize((RES, RES), Image.BICUBIC)) for im in imgs[i:i + bs]]))
        x = ((x.permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(pixel_values=x).last_hidden_state.float()
        cls.append(h[:, 0].cpu()); patches.append(h[:, 1:].cpu())
    return torch.cat(cls).numpy(), torch.cat(patches).numpy()   # (T,768), (T,1024,768)

demos = []
t0 = time.time()
for n, f in enumerate(files):
    d = load(f)
    d["cls"], P = dino(d["img"])
    d["patches"] = P.astype(np.float16)
    demos.append(d)
    print(f"[{n+1}/{len(files)}] ep {d['ep']} T={len(d['img'])}  {time.time()-t0:.0f}s", flush=True)
demos.sort(key=lambda d: d["ep"])

# ------------------------------------------------------------------ patch clusters -> centres (x, y, mass)
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
sample = np.concatenate([d["patches"][::5].reshape(-1, 768).astype(np.float32) for d in demos])
sample = sample[rng.choice(len(sample), size=min(150_000, len(sample)), replace=False)]
pca64 = PCA(n_components=64, random_state=0).fit(sample)
km = MiniBatchKMeans(n_clusters=K, random_state=0, batch_size=4096, n_init=3).fit(pca64.transform(sample))
print("clusters fit on", len(sample), "patches; PCA64 var explained %.2f" % pca64.explained_variance_ratio_.sum(), flush=True)
gy, gx = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
gx = (gx.reshape(-1) + 0.5) / G; gy = (gy.reshape(-1) + 0.5) / G   # patch centre coordinates in [0,1], x right, y down
for d in demos:
    T = len(d["img"]); cen = np.zeros((T, K, 3), np.float32); lab_all = np.zeros((T, G * G), np.int16)
    prev = np.tile([0.5, 0.5], (K, 1))
    for t in range(T):
        lab = km.predict(pca64.transform(d["patches"][t].astype(np.float32)))
        lab_all[t] = lab
        for j in range(K):
            m = lab == j
            if m.any():
                prev[j] = [gx[m].mean(), gy[m].mean()]
            cen[t, j, :2] = prev[j]; cen[t, j, 2] = m.mean()
    d["centres"] = cen; d["labels"] = lab_all
    del d["patches"]

# ------------------------------------------------------------------ representations and geometry (no smoothing)
def step_norm(h): return np.linalg.norm(np.diff(h, axis=0), axis=1)
scale_cls = np.mean([step_norm(d["cls"]).mean() for d in demos])
scale_cen = np.mean([step_norm(d["centres"].reshape(len(d["centres"]), -1)).mean() for d in demos])
REPS = ["cls", "centres", "combined"]
def rep(d, name):
    if name == "cls": return d["cls"].astype(np.float64)
    if name == "centres": return d["centres"].reshape(len(d["centres"]), -1).astype(np.float64)
    return np.concatenate([d["cls"] / scale_cls, d["centres"].reshape(len(d["centres"]), -1) / scale_cen], axis=1).astype(np.float64)

def geometry(h):
    """speed_t for t=0..T-2 (step t->t+1); bend_t for t=1..T-2 (angle at frame t between incoming and outgoing steps)."""
    dlt = np.diff(h, axis=0)
    speed = np.linalg.norm(dlt, axis=1)
    a, b = dlt[:-1], dlt[1:]
    cosang = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    bend = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    bend_full = np.full(len(h), np.nan); bend_full[1:-1] = bend
    speed_full = np.full(len(h), np.nan); speed_full[:-1] = speed
    return speed_full, bend_full

def events(d):
    g = np.sign(d["act"][:, 6]); fl = np.where(np.diff(g) != 0)[0] + 1
    ev = []
    fing = d["state"][:, 6]
    for f in fl:
        kind = "grasp_cmd" if g[f] > 0 else "release_cmd"
        ev.append((int(f), kind))
        if kind == "grasp_cmd":   # contact: fingers stop moving after closing starts
            v = np.abs(np.diff(fing[f:f + 40]))
            moved = np.where(v > 5e-4)[0]
            if len(moved):
                after = np.where((v[moved[0]:] < 5e-4))[0]
                if len(after): ev.append((int(f + moved[0] + after[0]), "contact"))
    eef = d["state"][:, :3]; sp = np.linalg.norm(np.diff(eef, axis=0), axis=1)
    thr = np.percentile(sp, 25)
    for t in range(2, len(sp) - 2):
        if sp[t] < thr and sp[t] <= sp[t - 1] and sp[t] <= sp[t + 1] and sp[t] < sp[t - 2] and sp[t] < sp[t + 2]:
            ev.append((t, "eef_pause"))
    return sorted(ev)

for d in demos:
    d["events"] = events(d)
    d["geo"] = {r: geometry(rep(d, r)) for r in REPS}
n_ev = {k: sum(1 for d in demos for _, kk in d["events"] if kk == k) for k in ["grasp_cmd", "release_cmd", "contact", "eef_pause"]}
print("events:", n_ev, flush=True)

# ------------------------------------------------------------------ stats
def peaks(x, k, min_dist=5):
    x = np.nan_to_num(x, nan=-1); order = np.argsort(-x); out = []
    for i in order:
        if all(abs(i - j) >= min_dist for j in out): out.append(int(i))
        if len(out) >= k: break
    return out
stats = {}
for r in REPS:
    inside, outside, zs, hit, hit_rand = [], [], [], [], []
    for d in demos:
        bend = d["geo"][r][1]; T = len(bend); valid = ~np.isnan(bend)
        evf = [t for t, k in d["events"] if k in ("grasp_cmd", "release_cmd", "contact")]
        if not evf: continue
        m = np.zeros(T, bool)
        for f in evf: m[max(0, f - W_EV): f + W_EV + 1] = True
        bi, bo = bend[m & valid], bend[~m & valid]
        if len(bi) == 0 or len(bo) == 0: continue
        inside.append(bi.mean()); outside.append(bo.mean())
        null = np.array([np.nanmean(bend[np.roll(m, int(rng.integers(T))) & valid]) for _ in range(200)])
        zs.append((bi.mean() - null.mean()) / (null.std() + 1e-9))
        pk = peaks(bend, len(evf))
        hit.append(np.mean([min(abs(p - f) for p in pk) <= W_EV for f in evf]))
        hit_rand.append(np.mean([np.mean([min(abs(p - f) for p in rng.choice(np.arange(1, T - 1), size=len(evf), replace=False)) <= W_EV for f in evf]) for _ in range(50)]))
    stats[r] = dict(bend_near_events=float(np.mean(inside)), bend_elsewhere=float(np.mean(outside)), ratio=float(np.mean(inside) / np.mean(outside)),
                    z_mean=float(np.mean(zs)), frac_z_gt2=float(np.mean(np.array(zs) > 2)), peak_hit=float(np.mean(hit)), peak_hit_random=float(np.mean(hit_rand)),
                    mean_speed=float(np.nanmean(np.concatenate([d["geo"][r][0] for d in demos]))), n_demos=len(zs))
    print(f"{r:9s} bend near/else {stats[r]['bend_near_events']:.1f}/{stats[r]['bend_elsewhere']:.1f} deg  ratio {stats[r]['ratio']:.2f}  z {stats[r]['z_mean']:+.2f}  "
          f"demos z>2 {stats[r]['frac_z_gt2']:.2f}  peak hit {stats[r]['peak_hit']:.2f} vs random {stats[r]['peak_hit_random']:.2f}", flush=True)
json.dump(dict(task=TASK, task_name=task_name, n_demos=len(demos), events=n_ev, stats=stats), open(os.path.join(OUT, "stats.json"), "w"), indent=1)

# ------------------------------------------------------------------ figures
EVC = {"grasp_cmd": "#e34948", "release_cmd": "#2a78d6", "contact": "#eda100", "eef_pause": "#9aa3ad"}
def vlines(ax, d):
    for t, k in d["events"]:
        ax.axvline(t, color=EVC[k], lw=1.2 if k != "eef_pause" else 0.8, ls="--" if k != "eef_pause" else ":", alpha=0.9 if k != "eef_pause" else 0.6)
def legend_events(fig):
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=c, ls="--") for c in EVC.values()], list(EVC), loc="upper right", fontsize=8, ncol=4)

show = demos[:3]
for d in show:
    fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    ax[0].plot(d["act"][:, 6], color="#1b2230", lw=1, label="gripper command"); ax[0].plot(d["state"][:, 6] * 25, color="#0b7285", lw=1, label="finger position x25")
    ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_ylabel("gripper"); vlines(ax[0], d)
    for i, r in enumerate(REPS):
        sp, be = d["geo"][r]; a = ax[i + 1]
        a.plot(be, color="#1b2230", lw=1); a.set_ylabel(f"{r}\nbend (deg)"); a.set_ylim(0, 180)
        a2 = a.twinx(); a2.plot(sp, color="#0b7285", lw=1, alpha=.8); a2.set_ylabel("speed", color="#0b7285"); a2.tick_params(axis="y", colors="#0b7285")
        vlines(a, d)
    ax[-1].set_xlabel("frame (10 fps)"); legend_events(fig)
    fig.suptitle(f"task {TASK} ep {d['ep']}: {task_name}  |  black: bend (no smoothing), teal: speed", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(OUT, f"demo_{d['ep']:04d}_timeseries.png"), dpi=110); plt.close(fig)

# PCA-3 bases fit on all frames of all demos, per representation (shared coordinates across demos)
bases = {r: PCA(n_components=3, random_state=0).fit(np.concatenate([rep(d, r) for d in demos])) for r in REPS}
for d in demos:
    d["p3"] = {r: bases[r].transform(rep(d, r)) for r in REPS}
for d in show:
    fig = plt.figure(figsize=(16, 5.2))
    for i, r in enumerate(REPS):
        a = fig.add_subplot(1, 3, i + 1, projection="3d"); p = d["p3"][r]; T = len(p)
        a.scatter(p[:, 0], p[:, 1], p[:, 2], c=np.arange(T), cmap="viridis", s=6); a.plot(p[:, 0], p[:, 1], p[:, 2], color="#1b2230", lw=0.5, alpha=.6)
        for t, k in d["events"]:
            if k != "eef_pause": a.scatter(p[t, 0], p[t, 1], p[t, 2], color=EVC[k], s=60, marker="o", edgecolor="k")
        a.set_title(f"{r}: PCA-3 path, colour = time", fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_zticks([])
    fig.suptitle(f"ep {d['ep']}  red grasp cmd, blue release cmd, yellow contact", fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"demo_{d['ep']:04d}_path3d.png"), dpi=110); plt.close(fig)

for d in show:
    fig, ax = plt.subplots(len(REPS), 5, figsize=(15, 3.3 * len(REPS)))
    for i, r in enumerate(REPS):
        pk = peaks(d["geo"][r][1], 5)
        for j, t in enumerate(sorted(pk)):
            ax[i, j].imshow(d["img"][t]); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            near = min(((abs(t - f), k) for f, k in d["events"] if k != "eef_pause"), default=(None, "none"))
            ax[i, j].set_title(f"{r} peak frame {t}, bend {d['geo'][r][1][t]:.0f}°\nnearest event {near[1]} Δ={near[0]}", fontsize=8)
    fig.suptitle(f"ep {d['ep']}: frames at the five largest bend peaks", fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"demo_{d['ep']:04d}_filmstrip.png"), dpi=100); plt.close(fig)

fig, ax = plt.subplots(2, len(REPS), figsize=(16, 7), gridspec_kw=dict(height_ratios=[3, 1]), sharex=True)
for i, r in enumerate(REPS):
    xs = np.linspace(0, 1, 200); curves = []
    for d in demos:
        be = d["geo"][r][1]; T = len(be); t = np.arange(T) / (T - 1); v = ~np.isnan(be)
        c = np.interp(xs, t[v], be[v]); curves.append(c); ax[0, i].plot(xs, c, color="#1b2230", lw=0.5, alpha=0.25)
    ax[0, i].plot(xs, np.mean(curves, 0), color="#e34948", lw=2, label="mean of all demos"); ax[0, i].set_title(f"{r}: bend vs normalised time, {len(demos)} demos", fontsize=9); ax[0, i].set_ylim(0, 180); ax[0, i].legend(fontsize=8)
    for k in ["grasp_cmd", "release_cmd", "contact"]:
        pos = [t / (len(d["img"]) - 1) for d in demos for t, kk in d["events"] if kk == k]
        ax[1, i].hist(pos, bins=40, range=(0, 1), color=EVC[k], alpha=0.6, label=k)
    ax[1, i].legend(fontsize=7); ax[1, i].set_xlabel("normalised time")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "overlay_bend.png"), dpi=110); plt.close(fig)

fig = plt.figure(figsize=(16, 5.2))
for i, r in enumerate(REPS):
    a = fig.add_subplot(1, 3, i + 1, projection="3d")
    for n, d in enumerate(demos):
        p = d["p3"][r]; a.plot(p[:, 0], p[:, 1], p[:, 2], lw=0.6, alpha=0.5, color=plt.cm.tab20(n % 20))
    a.set_title(f"{r}: all {len(demos)} demo paths, shared PCA-3", fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_zticks([])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "paths_all.png"), dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
y = np.arange(len(REPS))
ax[0].barh(y - 0.2, [stats[r]["peak_hit"] for r in REPS], 0.4, color="#1b2230", label="bend peaks")
ax[0].barh(y + 0.2, [stats[r]["peak_hit_random"] for r in REPS], 0.4, color="#b0b7c3", label="random frames")
ax[0].set_yticks(y); ax[0].set_yticklabels(REPS); ax[0].set_title(f"events within ±{W_EV} frames of a bend peak", fontsize=9); ax[0].legend(fontsize=8)
ax[1].barh(y, [stats[r]["ratio"] for r in REPS], color="#1b2230"); ax[1].axvline(1, color="#999", lw=1)
ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_title("bend near events / elsewhere", fontsize=9)
for a in ax: a.grid(axis="x", color="#e6e6e6"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "alignment.png"), dpi=120); plt.close(fig)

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
rr.init("aktok_surface_probe")
RRD = os.path.join(OUT, f"surface_task{TASK:02d}.rrd")
rr.save(RRD)
CC = (plt.cm.tab20(np.arange(K))[:, :3] * 255).astype(np.uint8)
REPC = {"cls": (27, 34, 48), "centres": (11, 114, 133), "combined": (227, 73, 72)}
log_static("about", rr.TextDocument(f"LIBERO task {TASK}: {task_name}\n{len(demos)} demos, third-person camera, frozen DINOv2-B at 448px.\n"
    f"Per frame: CLS token, {K} patch-cluster centres (x, y, mass), combined.\nspeed = |h(t+1)-h(t)|, bend = turning angle at frame t, no smoothing.\n"
    f"Events: grasp_cmd/release_cmd = gripper command flips; contact = fingers stall after closing (derived, not a simulator log); eef_pause = end-effector speed minima.\n"
    f"Entities: demo_<ep>/camera (+centres), demo_<ep>/path/<rep> (shared PCA-3), demo_<ep>/plots/*, demo_<ep>/events. all/paths/<rep>: every demo."))
for r in REPS:
    for n, d in enumerate(demos):
        c = (np.array(plt.cm.tab20(n % 20)[:3]) * 255).astype(np.uint8)
        log_static(f"all/paths/{r}/demo_{d['ep']:04d}", rr.LineStrips3D([d["p3"][r].astype(np.float32)], colors=[c], radii=0.004))
for d in demos[:N_RR]:
    root = f"demo_{d['ep']:04d}"; T = len(d["img"])
    for r in REPS:
        log_static(f"{root}/path/{r}", rr.LineStrips3D([d["p3"][r].astype(np.float32)], colors=[REPC[r]], radii=0.006))
        evp = [d["p3"][r][t] for t, k in d["events"] if k != "eef_pause"]; evc = [tuple(int(v * 255) for v in matplotlib.colors.to_rgb(EVC[k])) for t, k in d["events"] if k != "eef_pause"]
        if evp: log_static(f"{root}/path/{r}/events", rr.Points3D(np.array(evp, np.float32), colors=evc, radii=0.02))
        series_style(f"{root}/plots/bend/{r}", REPC[r], f"bend {r}"); series_style(f"{root}/plots/speed/{r}", REPC[r], f"speed {r}")
    series_style(f"{root}/plots/gripper/command", (27, 34, 48), "gripper command"); series_style(f"{root}/plots/gripper/finger", (11, 114, 133), "finger position")
    evmap = {}
    for t, k in d["events"]: evmap.setdefault(t, []).append(k)
    for t in range(T):
        set_time(t)
        rr.log(f"{root}/camera", rr.Image(d["img"][t]).compress(jpeg_quality=85))
        cen = d["centres"][t]
        rr.log(f"{root}/camera/centres", rr.Points2D(cen[:, :2] * 256, colors=CC, radii=2 + 30 * cen[:, 2]))
        for r in REPS:
            rr.log(f"{root}/path/{r}/head", rr.Points3D([d["p3"][r][t].astype(np.float32)], colors=[REPC[r]], radii=0.03))
            sp, be = d["geo"][r]
            if not np.isnan(sp[t]): scalar(f"{root}/plots/speed/{r}", sp[t])
            if not np.isnan(be[t]): scalar(f"{root}/plots/bend/{r}", be[t])
        scalar(f"{root}/plots/gripper/command", d["act"][t, 6]); scalar(f"{root}/plots/gripper/finger", d["state"][t, 6] * 25)
        scalar(f"{root}/plots/event_marker", 1.0 if any(k != "eef_pause" for k in evmap.get(t, [])) else 0.0)
        for k in evmap.get(t, []):
            rr.log(f"{root}/events", rr.TextLog(f"frame {t}: {k}", level="INFO" if k != "eef_pause" else "DEBUG"))
    for r in REPS:
        for p in peaks(d["geo"][r][1], 5):
            set_time(p); rr.log(f"{root}/peaks/{r}", rr.TextLog(f"{r}: bend peak {d['geo'][r][1][p]:.0f} deg at frame {p}", level="WARN"))
print("rerun saved", RRD, os.path.getsize(RRD) / 1e6, "MB", flush=True)

with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
    f.write(f"# Surface probe, LIBERO task {TASK}: {task_name}\n\n{len(demos)} demos, events {n_ev}. Bend = turning angle per frame, no smoothing. Event window ±{W_EV} frames (grasp/release commands and derived contact).\n\n")
    f.write("| representation | bend near events / elsewhere (deg) | ratio | mean z | demos z>2 | events within ±4 of a bend peak | random |\n|---|---|---|---|---|---|---|\n")
    for r in REPS:
        s = stats[r]; f.write(f"| {r} | {s['bend_near_events']:.1f} / {s['bend_elsewhere']:.1f} | {s['ratio']:.2f} | {s['z_mean']:+.2f} | {s['frac_z_gt2']:.2f} | {s['peak_hit']:.2f} | {s['peak_hit_random']:.2f} |\n")
print("DONE", flush=True)
