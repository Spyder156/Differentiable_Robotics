"""Evaluate coherence chunking on held-out LIBERO-10 surfaces: smoothed frozen DINO (cls+grid and cls only), Inertia v1b.
Metrics per surface and threshold: chunks/episode, chunk length spread, chunk length for chunks that contain a gripper event
vs chunks that do not (short where the motion varies?), boundary repeatability across demos of a task (random = 1),
gripper events within 4 frames of a boundary vs random. Figures: stacked chunk strips of 12 demos of task 0 with event
ticks; chunk-length histograms. Rerun: one demo per surface with the manifold (uniform scaling), hand path, strip.
"""
import os, json, glob, numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
CHUNKER = os.environ.get("CHUNKER", "turns")
if CHUNKER == "turns":
    from chunk_turns import chunk_turns
    PROMS = [float(x) for x in os.environ.get("PROMS", "0.1,0.15,0.2").split(",")]; WS = [tuple(int(y) for y in x.split("-")) for x in os.environ.get("WS", "5,3-5-8").split(",")]
    SETTINGS = [(p, W) for W in WS for p in PROMS]; chunk = lambda h, p, W: chunk_turns(h, p, 5, W); setname = lambda p, W: f"prom{p}_W{'-'.join(map(str, W))}"
else:
    from chunk_coherence import chunk as chunk_c
    SETTINGS = [(float(x), None) for x in os.environ.get("CS", "0.97,0.95,0.9,0.85").split(",")]; chunk = lambda h, c, _: chunk_c(h, c, 3); setname = lambda c, _: f"c{c}"
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); rng = np.random.default_rng(0)
FR = os.path.join(ROOT, "frames224"); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r"); index = {e["ep"]: e for e in json.load(open(os.path.join(FR, "index.json")))}
OUT = os.path.join(ROOT, f"chunk_eval_{CHUNKER}"); os.makedirs(OUT, exist_ok=True)
demos = []
for f in sorted(glob.glob(os.path.join(ROOT, "encoder_v1b", "features_step6000", "episode_*.npz"))):
    z = np.load(f); fr = z["frozen"].astype(np.float32); demos.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), state=z["state"], act=z["actions"],
        surf={"frozen cls+grid, smoothed σ4": gaussian_filter1d(fr, 4, axis=0, mode="nearest"), "frozen cls, smoothed σ4": gaussian_filter1d(fr[:, :768], 4, axis=0, mode="nearest"),
              "Inertia v1b, raw": z["trained"].astype(np.float32), "Inertia v1b, smoothed σ2": gaussian_filter1d(z["trained"].astype(np.float32), 2, axis=0, mode="nearest")}))
print("episodes", len(demos), flush=True)
def events(a): g = np.sign(a[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
def eef_stops(st):   # motion boundaries from the robot state (never an input, only a check): local minima of smoothed eef speed below its 30th pct
    sp = gaussian_filter1d(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1), 1.5); thr = np.percentile(sp, 30)
    return [t for t in range(3, len(sp) - 3) if sp[t] < thr and sp[t] == sp[t - 3:t + 4].min()]
res = {}
for sname in demos[0]["surf"]:
    res[sname] = {}
    for (par, W) in SETTINGS:
        key = setname(par, W); nch, lens, len_ev, len_noev, hit, hitr, shit, shitr, pos = [], [], [], [], [], [], [], [], {}
        for d in demos:
            h = d["surf"][sname]; T = len(h); cuts = chunk(h, par, W); d.setdefault("cuts", {})[(sname, key)] = cuts; ev = events(d["act"]); stp = eef_stops(d["state"])
            nch.append(len(cuts) - 1); L = np.diff(cuts); lens += L.tolist()
            for s_, t_ in zip(cuts[:-1], cuts[1:]): (len_ev if any(s_ <= f < t_ for f in ev) else len_noev).append(t_ - s_)
            inner = cuts[1:-1]; pos.setdefault(d["task"], []).extend([x / (T - 1) for x in inner])
            if inner:
                rnd = [rng.choice(np.arange(1, T - 1), len(inner), replace=False) for _ in range(10)]
                if ev: hit.append(np.mean([min(abs(x - f) for x in inner) <= 4 for f in ev])); hitr.append(np.mean([np.mean([min(abs(x - f) for x in r_) <= 4 for f in ev]) for r_ in rnd]))
                if stp: shit.append(np.mean([min(abs(x - f) for x in inner) <= 4 for f in stp])); shitr.append(np.mean([np.mean([min(abs(x - f) for x in r_) <= 4 for f in stp]) for r_ in rnd]))
        rep = []
        for task, p in pos.items():
            if len(p) < 20: continue
            hist = np.histogram(p, bins=40, range=(0, 1))[0]; null = np.array([np.histogram(rng.uniform(0, 1, len(p)), bins=40, range=(0, 1))[0].max() for _ in range(200)]); rep.append(hist.max() / np.percentile(null, 95))
        r = dict(chunks_median=float(np.median(nch)), len_p10=float(np.percentile(lens, 10)), len_median=float(np.median(lens)), len_p90=float(np.percentile(lens, 90)),
                 len_with_event=float(np.median(len_ev)) if len_ev else None, len_without_event=float(np.median(len_noev)) if len_noev else None,
                 repeat=float(np.mean(rep)) if rep else None, event_hit=float(np.mean(hit)) if hit else None, event_hit_random=float(np.mean(hitr)) if hitr else None,
                 stop_hit=float(np.mean(shit)) if shit else None, stop_hit_random=float(np.mean(shitr)) if shitr else None)
        res[sname][key] = r
        print(f"{sname:28s} {key:16s} chunks {r['chunks_median']:4.0f}  len p10/med/p90 {r['len_p10']:3.0f}/{r['len_median']:3.0f}/{r['len_p90']:3.0f}  len with/without event {r['len_with_event']}/{r['len_without_event']}  repeat {r['repeat']:.2f}  gripper-hit {r['event_hit']:.2f}/{r['event_hit_random']:.2f}  stop-hit {r['stop_hit']:.2f}/{r['stop_hit_random']:.2f}", flush=True)
json.dump(res, open(os.path.join(OUT, "chunk_eval.json"), "w"), indent=1)
# ---- stacked strips, 12 demos of task 0, per surface at the middle threshold
PAL = plt.get_cmap("tab20")
dd = [d for d in demos if d["task"] == 0][:12]; cmid = setname(*SETTINGS[int(os.environ.get("VIZ_SETTING", "0"))])
fig, ax = plt.subplots(len(res), 1, figsize=(14, 2.6 * len(res)))
for i, sname in enumerate(res):
    a = ax[i]
    for r_, d in enumerate(dd):
        cuts = d["cuts"][(sname, cmid)]; T = len(d["act"])
        for k, (s, t) in enumerate(zip(cuts[:-1], cuts[1:])): a.barh(r_, (t - s) / T, left=s / T, height=0.8, color=PAL(k % 20))
        for f in events(d["act"]): a.plot([f / T, f / T], [r_ - 0.45, r_ + 0.45], color="k", lw=1.2)
        for f in eef_stops(d["state"]): a.plot(f / T, r_ - 0.42, marker="^", color="red", ms=4)
    a.set_xlim(0, 1); a.set_yticks([]); a.set_title(f"{sname}, {cmid}: chunks of 12 demos of task 0 (colours), black ticks = gripper flips, red triangles = eef stops", fontsize=9)
ax[-1].set_xlabel("normalised time"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "strips_task0.png"), dpi=110); plt.close(fig)
# ---- rerun: one demo for the two most relevant surfaces
import rerun as rr, rerun.blueprint as rrb
def ubox(p): p = np.asarray(p, np.float32); c = (p.max(0) + p.min(0)) / 2; s = (p.max(0) - p.min(0)).max() / 2 + 1e-9; return ((p - c) / s).astype(np.float32)   # one scale for all axes
d = dd[0]; E = index[d["ep"]]; T = len(d["act"]); eef = ubox(d["state"][:, :3]); ev = events(d["act"])
for sname in ["frozen cls+grid, smoothed σ4", "Inertia v1b, smoothed σ2"]:
    tag = sname.replace(" ", "_").replace(",", "").replace("+", "").replace("σ", "s"); cuts = d["cuts"][(sname, cmid)]; segs = list(zip(cuts[:-1], cuts[1:])); seg_of = np.zeros(T, int)
    for k, (s, t) in enumerate(segs): seg_of[s:t] = k
    p = ubox(PCA(n_components=3, random_state=0).fit_transform(d["surf"][sname]))
    rr.init(f"aktok_chunks_{tag}")
    bp = rrb.Blueprint(rrb.Grid(rrb.Spatial2DView(origin="camera", name="camera"), rrb.Spatial3DView(origin="manifold", name=f"manifold: {sname}"), rrb.Spatial3DView(origin="robot", name="robot hand path (uniform scale)"), rrb.Spatial2DView(origin="strip", name="chunks over time"), grid_columns=2), collapse_panels=True)
    RRD = os.path.join(OUT, f"demo_{d['ep']:04d}_{tag}.rrd"); rr.save(RRD, default_blueprint=bp)
    rr.log("strip/profile", rr.LineStrips2D([np.stack([np.arange(T), 39 - 24 * chunk_turns(d["surf"][sname], 0.1, 5, (3, 5, 8), return_profile=True)[1]], 1)], colors=[(255, 255, 255)], radii=0.6), static=True) if CHUNKER == "turns" else None
    rr.log("manifold/path", rr.LineStrips3D([p], colors=[(150, 158, 168)], radii=0.012), static=True); rr.log("manifold/chunk_ends", rr.Points3D(p[cuts[1:-1]], colors=[(20, 20, 20)] * (len(cuts) - 2), radii=0.035), static=True)
    rr.log("robot/path", rr.LineStrips3D([eef], colors=[(150, 158, 168)], radii=0.012), static=True); rr.log("robot/chunk_ends", rr.Points3D(eef[cuts[1:-1]], colors=[(20, 20, 20)] * (len(cuts) - 2), radii=0.035), static=True)
    strip = np.zeros((40, T, 3), np.uint8)
    for k, (s, t) in enumerate(segs): strip[:24, s:t] = (np.array(PAL(k % 20)[:3]) * 255).astype(np.uint8)
    g = d["act"][:, 6] > 0; strip[28:, :] = np.where(g[None, :, None], 30, 220); rr.log("strip/chunks", rr.Image(strip), static=True)
    for t in range(T):
        rr.set_time("frame", sequence=t); rr.set_time("time_s", duration=t / 10); k = seg_of[t]; s, tt = segs[k]; col = (np.array(PAL(k % 20)[:3]) * 255).astype(int).tolist()
        rr.log("camera/image", rr.Image(np.ascontiguousarray(img[E["start"] + t])).compress(jpeg_quality=85))
        rr.log("manifold/current_chunk", rr.LineStrips3D([p[s:tt]], colors=[col], radii=0.022)); rr.log("manifold/now", rr.Points3D([p[t]], colors=[col], radii=0.06))
        rr.log("robot/current_chunk", rr.LineStrips3D([eef[s:tt]], colors=[col], radii=0.022)); rr.log("robot/now", rr.Points3D([eef[t]], colors=[col], radii=0.06))
        rr.log("strip/cursor", rr.LineStrips2D([[[t, 0], [t, 39]]], colors=[(255, 255, 255)], radii=0.8))
    print("saved", RRD, flush=True)
print("DONE chunk_eval", flush=True)
