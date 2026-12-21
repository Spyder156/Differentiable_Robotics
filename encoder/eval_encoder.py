"""Evaluate a trained encoder checkpoint against frozen DINO on the held-out suite (LIBERO-10, task_index 0-9).
Per frame vectors: trained h (2304) and frozen f (13056), both exported per episode for the policy swap test.
Metrics (no smoothing): bend at gaps 1/3/5/10, pause floor, 1px-shift ratio (A: vs next-frame step at the same frame;
B: vs the episode's median step), label-free repeatability of top-8 bend peaks along the arc, gripper-event side-check.
Figures + a Rerun recording of 4 held-out demos with the two surfaces under separate entity roots (frozen/, trained/).
"""
import os, json, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
os.environ.setdefault("MODE", "full")
sys.argv = sys.argv[:1]
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ.get("RUN", "encoder_v1a"); STEP = int(os.environ.get("STEP", "6000"))
OUT = os.path.join(ROOT, RUN, f"eval_step{STEP}"); FEAT = os.path.join(ROOT, RUN, f"features_step{STEP}"); os.makedirs(OUT, exist_ok=True); os.makedirs(FEAT, exist_ok=True)
dev = "cuda"; rng = np.random.default_rng(0); GAPS = [1, 3, 5, 10]; NPK = 8; NB = 40; W_EV = 4

# ---- reuse model/data definitions from the trainer without running it: import the pieces we need
FR = os.path.join(ROOT, "frames224"); MM = os.path.join(FR, "all_img.npy"); index = json.load(open(os.path.join(FR, "index.json"))); STATE = np.load(os.path.join(FR, "all_state.npy"))
ACT = {}
held = [e for e in index if e["task"] < 10]
from transformers import Dinov2Model
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def to_input(x): return ((x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0) - MEAN) / STD
def shift1(x): return F.pad(x, (1, 0, 1, 0), mode="replicate")[:, :, :-1, :-1]
def pool_grid(t): B = t.shape[0]; g = t.reshape(B, 16, 16, -1).permute(0, 3, 1, 2); return F.adaptive_avg_pool2d(g, 4).permute(0, 2, 3, 1).reshape(B, 16, -1)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-base")
        self.head_cls = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 256)); self.head_grid = nn.Linear(768, 128)
    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state; return torch.cat([self.head_cls(h[:, 0]), self.head_grid(pool_grid(h[:, 1:])).flatten(1)], dim=1)
class Frozen(nn.Module):
    def __init__(self): super().__init__(); self.m = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
    def forward(self, x): h = self.m(pixel_values=x).last_hidden_state; return torch.cat([h[:, 0], pool_grid(h[:, 1:]).flatten(1)], dim=1)
ck = torch.load(os.path.join(ROOT, RUN, f"{RUN}_step{STEP}.pt"), map_location="cpu")
enc = Encoder(); enc.backbone.load_state_dict(ck["backbone"]); enc.head_cls.load_state_dict(ck["head_cls"]); enc.head_grid.load_state_dict(ck["head_grid"]); enc = enc.eval().to(dev)
frozen = Frozen().eval().to(dev)
for p in list(enc.parameters()) + list(frozen.parameters()): p.requires_grad_(False)
MODELS = {"frozen": frozen, "trained": enc}
img = np.load(MM, mmap_mode="r")

@torch.no_grad()
def embed(model, e, bs=96):
    out = []
    for i in range(e["start"], e["start"] + e["T"], bs):
        x = to_input(torch.from_numpy(np.ascontiguousarray(img[i:min(i + bs, e["start"] + e["T"])])))
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x).float().cpu())
    return torch.cat(out).numpy()
def pause_frames(s):
    sp = np.linalg.norm(np.diff(s[:, :3], axis=0), axis=1); thr = np.percentile(sp, 25)
    return [t for t in range(2, len(sp) - 2) if sp[t] < thr and sp[t] <= sp[t-1] and sp[t] <= sp[t+1] and sp[t] < sp[t-2] and sp[t] < sp[t+2]]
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
def geometry(h):
    T = len(h); out = {}; dl = np.diff(h, axis=0); sp = np.linalg.norm(dl, axis=1); out["speed"] = np.r_[sp, np.nan]; arc = np.r_[0, np.cumsum(sp)]
    for g in GAPS:
        bend = np.full(T, np.nan)
        if T > 2 * g:
            a, b = h[g:-g] - h[:-2 * g], h[2 * g:] - h[g:-g]
            c = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12); bend[g:-g] = np.degrees(np.arccos(np.clip(c, -1, 1)))
        out[f"bend_g{g}"] = bend
    out["arc_norm"] = arc / (arc[-1] + 1e-12); return out
def peaks(x, k, min_dist=5):
    x = np.nan_to_num(x, nan=-1); order = np.argsort(-x); out = []
    for i in order:
        if x[i] < 0: break
        if all(abs(i - j) >= min_dist for j in out): out.append(int(i))
        if len(out) >= k: break
    return out

# ---- actions for events: read from the per-episode npz (frames224 keeps actions)
t0 = time.time(); demos = []
for n, e in enumerate(held):
    z = np.load(os.path.join(FR, f"episode_{e['ep']:06d}.npz")); s = z["state"]; a = z["actions"]
    d = dict(e=e, state=s, act=a, ev=events(s, a), geo={}, feats={})
    for name, m in MODELS.items():
        h = embed(m, e); d["feats"][name] = h; d["geo"][name] = geometry(h)
    np.savez(os.path.join(FEAT, f"episode_{e['ep']:06d}.npz"), trained=d["feats"]["trained"].astype(np.float16), frozen=d["feats"]["frozen"].astype(np.float16), state=s, actions=a, task_index=e["task"], episode_index=e["ep"])
    demos.append(d)
    if n % 50 == 0: print(f"[{n+1}/{len(held)}] ep {e['ep']} T={e['T']}  {time.time()-t0:.0f}s", flush=True)
print("embedded", len(demos), "held-out demos", flush=True)

# ---- shift ratios on 200 random frames
pairs = [(i, int(t)) for i in rng.choice(len(demos), 40, replace=False) for t in rng.choice(demos[i]["e"]["T"] - 1, 5, replace=False)]
shift_stats = {}
with torch.no_grad():
    for name, m in MODELS.items():
        rA, rB = [], []
        for i, t in pairs:
            e = demos[i]["e"]; x = to_input(torch.from_numpy(np.ascontiguousarray(img[e["start"] + t: e["start"] + t + 2])))
            with torch.autocast("cuda", dtype=torch.bfloat16): f0 = m(x[:1]).float(); f1 = m(shift1(x[:1])).float(); fn = m(x[1:]).float()
            ds = (f1 - f0).norm().item(); dn = (fn - f0).norm().item(); med = float(np.nanmedian(demos[i]["geo"][name]["speed"]))
            rA.append(ds / (dn + 1e-9)); rB.append(ds / (med + 1e-9))
        shift_stats[name] = dict(shift_ratio_A_same_frame=float(np.median(rA)), shift_ratio_B_episode_median=float(np.median(rB)))

# ---- metrics
res = {}
for name in MODELS:
    r = dict(shift_stats[name]); floors = []
    for d in demos:
        sp = d["geo"][name]["speed"][:-1]; pf = [t for t in pause_frames(d["state"]) if t < len(sp)]
        if pf: floors.append(np.median(sp[pf]) / (np.percentile(sp, 90) + 1e-12))
    r["floor"] = float(np.median(floors))
    for g in GAPS:
        allb = np.concatenate([d["geo"][name][f"bend_g{g}"] for d in demos]); allb = allb[~np.isnan(allb)]
        pos = [float(d["geo"][name]["arc_norm"][p]) for d in demos for p in peaks(d["geo"][name][f"bend_g{g}"], NPK)]
        hist = np.histogram(pos, bins=NB, range=(0, 1))[0]
        null = np.array([np.histogram(rng.uniform(0, 1, len(pos)), bins=NB, range=(0, 1))[0].max() for _ in range(300)])
        # repeatability within task: pool per task (10 tasks), average the score
        rep_task = []
        for task in range(10):
            dd = [d for d in demos if d["e"]["task"] == task]
            pt = [float(d["geo"][name]["arc_norm"][p]) for d in dd for p in peaks(d["geo"][name][f"bend_g{g}"], NPK)]
            if len(pt) < 20: continue
            ht = np.histogram(pt, bins=NB, range=(0, 1))[0]; nt = np.array([np.histogram(rng.uniform(0, 1, len(pt)), bins=NB, range=(0, 1))[0].max() for _ in range(200)])
            rep_task.append(ht.max() / np.percentile(nt, 95))
        hit, hit_r = [], []
        for d in demos:
            evf = [t for t, k in d["ev"]]; T = d["e"]["T"]
            if not evf: continue
            pk = peaks(d["geo"][name][f"bend_g{g}"], NPK)
            if pk: hit.append(np.mean([min(abs(p - f) for p in pk) <= W_EV for f in evf]))
            hit_r.append(np.mean([np.mean([min(abs(p - f) for p in rng.choice(np.arange(g, T - g), NPK, replace=False)) <= W_EV for f in evf]) for _ in range(20)]))
        r[f"g{g}"] = dict(median_bend=float(np.median(allb)), p10=float(np.percentile(allb, 10)), p90=float(np.percentile(allb, 90)), frac_below_30=float((allb < 30).mean()),
                          repeat_all=float(hist.max() / np.percentile(null, 95)), repeat_per_task=float(np.mean(rep_task)), event_hit=float(np.mean(hit)), event_hit_random=float(np.mean(hit_r)))
    res[name] = r
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in r.items()}), flush=True)
json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
    f.write(f"# Encoder {RUN} step {STEP} vs frozen DINOv2-B on held-out LIBERO-10 ({len(demos)} demos)\n\n")
    f.write("| metric | frozen | trained |\n|---|---|---|\n")
    f.write(f"| pause floor | {res['frozen']['floor']:.3f} | {res['trained']['floor']:.3f} |\n")
    f.write(f"| 1px shift / next-frame step | {res['frozen']['shift_ratio_A_same_frame']:.2f} | {res['trained']['shift_ratio_A_same_frame']:.2f} |\n")
    f.write(f"| 1px shift / episode median step | {res['frozen']['shift_ratio_B_episode_median']:.2f} | {res['trained']['shift_ratio_B_episode_median']:.2f} |\n")
    for g in GAPS:
        a, b = res["frozen"][f"g{g}"], res["trained"][f"g{g}"]
        f.write(f"| bend gap {g}: median (p10–p90) | {a['median_bend']:.0f}° ({a['p10']:.0f}–{a['p90']:.0f}) | {b['median_bend']:.0f}° ({b['p10']:.0f}–{b['p90']:.0f}) |\n")
        f.write(f"| bend gap {g}: frames < 30° | {a['frac_below_30']:.2f} | {b['frac_below_30']:.2f} |\n")
        f.write(f"| bend gap {g}: peak repeatability per task (random = 1) | {a['repeat_per_task']:.2f} | {b['repeat_per_task']:.2f} |\n")
        f.write(f"| bend gap {g}: events near a peak / random | {a['event_hit']:.2f} / {a['event_hit_random']:.2f} | {b['event_hit']:.2f} / {b['event_hit_random']:.2f} |\n")

# ---- figures
EVC = {"grasp_cmd": "#e34948", "release_cmd": "#2a78d6", "contact": "#eda100"}
fig, ax = plt.subplots(1, len(GAPS), figsize=(4.2 * len(GAPS), 3.6))
for i, g in enumerate(GAPS):
    for name, c in [("frozen", "#9aa3ad"), ("trained", "#1b2230")]:
        allb = np.concatenate([d["geo"][name][f"bend_g{g}"] for d in demos]); allb = allb[~np.isnan(allb)]
        ax[i].hist(allb, bins=60, range=(0, 180), color=c, alpha=0.7, label=name, density=True)
    ax[i].set_title(f"bend at gap {g}", fontsize=9); ax[i].set_xlabel("degrees"); ax[i].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "bend_hist.png"), dpi=110); plt.close(fig)
for d in demos[:3]:
    fig, ax = plt.subplots(3, 2, figsize=(15, 8), sharex=True)
    for j, name in enumerate(["frozen", "trained"]):
        geo = d["geo"][name]; ax[0, j].plot(geo["speed"], color="#0b7285", lw=1); ax[0, j].set_title(f"ep {d['e']['ep']} task {d['e']['task']} · {name}: speed", fontsize=9)
        ax[1, j].plot(geo["bend_g1"], color="#1b2230", lw=1); ax[1, j].set_ylim(0, 180); ax[1, j].set_title("bend gap 1", fontsize=9)
        ax[2, j].plot(geo["bend_g5"], color="#1b2230", lw=1); ax[2, j].set_ylim(0, 180); ax[2, j].set_title("bend gap 5", fontsize=9)
        for a in ax[:, j]:
            for t, k in d["ev"]: a.axvline(t, color=EVC[k], lw=0.8, ls="--", alpha=.7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"demo_{d['e']['ep']:04d}_series.png"), dpi=100); plt.close(fig)
bases = {name: PCA(n_components=3, random_state=0).fit(np.concatenate([d["feats"][name] for d in demos[:60]])) for name in MODELS}
fig = plt.figure(figsize=(12, 5.2))
for j, name in enumerate(["frozen", "trained"]):
    a = fig.add_subplot(1, 2, j + 1, projection="3d")
    for n, d in enumerate([d for d in demos if d["e"]["task"] == demos[0]["e"]["task"]][:12]):
        p = bases[name].transform(d["feats"][name]); a.plot(p[:, 0], p[:, 1], p[:, 2], lw=0.7, alpha=0.6, color=plt.get_cmap("tab20")(n % 20))
    a.set_title(f"{name}: 12 demos of task {demos[0]['e']['task']}, shared PCA-3", fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_zticks([])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "paths_task.png"), dpi=110); plt.close(fig)
def ssm(h): return np.sqrt(((h[:, None, :] - h[None, :, :]) ** 2).sum(-1))
fig, ax = plt.subplots(2, 2, figsize=(10, 9))
for i, d in enumerate(demos[:2]):
    for j, name in enumerate(["frozen", "trained"]):
        ax[i, j].imshow(ssm(d["feats"][name]), cmap="viridis"); ax[i, j].set_title(f"ep {d['e']['ep']} · {name}: self-similarity", fontsize=9)
        for t, k in d["ev"]: ax[i, j].axvline(t, color=EVC[k], lw=0.6, ls="--"); ax[i, j].axhline(t, color=EVC[k], lw=0.6, ls="--")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "ssm.png"), dpi=100); plt.close(fig)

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
def to_rgb(M):
    lo, hi = np.nanpercentile(M, 1), np.nanpercentile(M, 99); return (plt.get_cmap("viridis")((np.clip(M, lo, hi) - lo) / (hi - lo + 1e-12))[..., :3] * 255).astype(np.uint8)
rr.init("aktok_encoder_eval"); RRD = os.path.join(OUT, f"{RUN}_step{STEP}.rrd"); rr.save(RRD)
log_static("about", rr.TextDocument(f"{RUN} step {STEP} vs frozen DINOv2-B, held-out LIBERO-10.\nEntity roots: frozen/ and trained/, each with path/demo_<ep> (shared PCA-3 per encoder), ssm/demo_<ep>, plots/demo_<ep>/{{speed,bend_g1,bend_g5}}.\ncamera/demo_<ep> is the frame. events/demo_<ep> are gripper flips and derived contact (reference only)."))
COL = {"frozen": (154, 163, 173), "trained": (27, 34, 48)}
for d in demos[:4]:
    e = d["e"]; ep = f"demo_{e['ep']:04d}"; T = e["T"]
    for name in MODELS:
        p3 = bases[name].transform(d["feats"][name]).astype(np.float32)
        log_static(f"{name}/path/{ep}", rr.LineStrips3D([p3], colors=[COL[name]], radii=0.006))
        log_static(f"{name}/ssm/{ep}", rr.Image(to_rgb(ssm(d["feats"][name]))))
        d[f"p3_{name}"] = p3
    evmap = {}
    for t, k in d["ev"]: evmap.setdefault(t, []).append(k)
    for t in range(T):
        set_time(t); rr.log(f"camera/{ep}", rr.Image(np.ascontiguousarray(img[e["start"] + t])).compress(jpeg_quality=85))
        for name in MODELS:
            rr.log(f"{name}/path/{ep}/head", rr.Points3D([d[f"p3_{name}"][t]], colors=[COL[name]], radii=0.03))
            rr.log(f"{name}/ssm/{ep}/cursor", rr.Points2D([[t, t]], colors=[(255, 255, 255)], radii=3))
            geo = d["geo"][name]
            if not np.isnan(geo["speed"][t]): scalar(f"{name}/plots/{ep}/speed", geo["speed"][t])
            for g in [1, 5]:
                if not np.isnan(geo[f"bend_g{g}"][t]): scalar(f"{name}/plots/{ep}/bend_g{g}", geo[f"bend_g{g}"][t])
        for k in evmap.get(t, []): rr.log(f"events/{ep}", rr.TextLog(f"frame {t}: {k}", level="INFO"))
print("rerun saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6)); print("DONE eval", flush=True)
