"""Rerun recordings for a tokenizer_train4 run (destination decoder): one demo per file.
camera | A: input manifold (PCA-3) | B: causal enriched manifold (PCA-3) | robot hand path, current chunk, decoded motion from the
current frame to the chunk's end (true h_t, true destination) | chunk strip with the velocity-change profile | actions true vs decoded.
env: RUN, NDEMO, TASK, CUTS/PROM/W/SEG_LEN as in training (read from log.json)."""
import os, json, glob, numpy as np, torch
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import rerun as rr, rerun.blueprint as rrb
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ.get("RUN", "tok5_turns_p01_s0"); NDEMO = int(os.environ.get("NDEMO", "2")); TASK = int(os.environ.get("TASK", "0"))
RD = os.path.join(ROOT, "tokenizer4", RUN); log = json.load(open(os.path.join(RD, "log.json")))
os.environ["CUTS"] = log["cuts"]; os.environ["PROM"] = str(log["prom"]); os.environ["W"] = "-".join(map(str, log["W"])); os.environ["SEG_LEN"] = str(log["seg_len"]); os.environ["DEC_LAYERS"] = str(log.get("dec_layers", 2)); os.environ["RUN"] = RUN
import tokenizer_train4 as T4
from chunk_turns import chunk_turns
dev = T4.dev; D = T4.D; OUT = os.path.join(RD, "viz"); os.makedirs(OUT, exist_ok=True)
nz = np.load(os.path.join(RD, "norm.npz")); x_mean, x_std, a_mean, a_std = nz["x_mean"], nz["x_std"], nz["a_mean"], nz["a_std"]
surf, dec = T4.Surface().to(dev).eval(), T4.Decoder().to(dev).eval(); ck = torch.load(os.path.join(RD, "model.pt"), map_location=dev); surf.load_state_dict(ck["surf"]); dec.load_state_dict(ck["dec"])
FR = os.path.join(ROOT, "frames224"); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r"); index = {e["ep"]: e for e in json.load(open(os.path.join(FR, "index.json")))}
def ubox(p): p = np.asarray(p, np.float32); c = (p.max(0) + p.min(0)) / 2; s = (p.max(0) - p.min(0)).max() / 2 + 1e-9; return ((p - c) / s).astype(np.float32)   # ONE scale for all axes
PAL = [(31, 79, 209), (227, 73, 72), (27, 158, 112), (237, 161, 0), (144, 81, 214), (11, 114, 133), (200, 120, 60), (90, 90, 90)]
files = sorted(glob.glob(os.path.join(ROOT, "frozen_feats", "episode_*.npz"))); show = []
for f in files:
    z = np.load(f)
    if int(z["task_index"]) == TASK: show.append((f, z))
    if len(show) >= NDEMO: break
for f, z in show:
    ep = int(z["episode_index"]); E = index[ep]; x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], 1); x = gaussian_filter1d(x, T4.SIGMA, axis=0, mode="nearest")
    act = z["actions"].astype(np.float32); state = z["state"]; T = len(x)
    if log["cuts"] == "turns_dino": cuts, prof, _ = chunk_turns(x, log["prom"], 5, tuple(log["W"]), return_profile=True)
    else: L_ = log["seg_len"]; cuts = list(range(0, T, L_)) + [T] if T % L_ else list(range(0, T + 1, L_)); prof = chunk_turns(x, 0.1, 5, (5,), return_profile=True)[1]
    e = dict(x=x, cuts=cuts)
    with torch.no_grad():
        X = torch.from_numpy((x - x_mean) / x_std).float()[None].to(dev); h = surf(X, torch.ones(1, T, dtype=torch.bool, device=dev))[0]
        hq, hend, hstart, delta, pad, idx = T4.pack_chunks([h], [e]); A = dec(hq, hend, hstart, delta, pad); pred = np.zeros((T, 7), np.float32)
        for n, (b, s, t) in enumerate(idx): pred[s:t] = A[n, :t - s].cpu().numpy()
        pred = pred * a_std + a_mean; h = h.cpu().numpy()
    p_in = ubox(PCA(3, random_state=0).fit_transform(x)); p_h = ubox(PCA(3, random_state=0).fit_transform(h)); eef = state[:, :3]; R = ubox(eef)
    scale = float(np.dot(np.diff(eef, axis=0).ravel(), act[:-1, :3].ravel()) / (np.dot(act[:-1, :3].ravel(), act[:-1, :3].ravel()) + 1e-9)); rscale = 2.0 / ((eef.max(0) - eef.min(0)).max() + 1e-9); ctr = (eef.max(0) + eef.min(0)) / 2
    segs = list(zip(cuts[:-1], cuts[1:])); seg_of = np.zeros(T, int)
    for k, (s, t) in enumerate(segs): seg_of[s:t] = k
    rr.init(f"aktok_{RUN}_ep{ep}")
    bp = rrb.Blueprint(rrb.Grid(rrb.Spatial2DView(origin="camera", name="camera"), rrb.Spatial3DView(origin="manifold_input", name="A: input manifold, smoothed DINO (PCA-3)"), rrb.Spatial3DView(origin="manifold_enriched", name="B: causal enriched manifold (PCA-3), destination = black sphere"),
        rrb.Spatial3DView(origin="robot", name="robot hand: current chunk, decoded motion to the chunk end (red)"), rrb.Spatial2DView(origin="strip", name=f"C: chunks ({log['cuts']}), velocity-change profile, cursor"), rrb.TimeSeriesView(origin="actions", name="D: actions true (dark) vs decoded from (h_t, h_end - h_t) (blue)"), grid_columns=3), collapse_panels=True)
    RRD = os.path.join(OUT, f"demo_{ep:04d}_{RUN}.rrd"); rr.save(RRD, default_blueprint=bp)
    for root, p in [("manifold_input", p_in), ("manifold_enriched", p_h), ("robot", R)]:
        rr.log(f"{root}/path", rr.LineStrips3D([p], colors=[(150, 158, 168)], radii=0.012), static=True); rr.log(f"{root}/chunk_ends", rr.Points3D(p[[t - 1 for s, t in segs]], colors=[(20, 20, 20)] * len(segs), radii=0.035), static=True)
        rr.log(f"{root}/start", rr.Points3D([p[0]], colors=[(27, 158, 112)], radii=0.045), static=True)
    strip = np.zeros((40, T, 3), np.uint8)
    for k, (s, t) in enumerate(segs): strip[:24, s:t] = PAL[k % len(PAL)]
    g = act[:, 6] > 0; strip[28:, :] = np.where(g[None, :, None], np.array([[[30, 30, 30]]]), np.array([[[220, 220, 220]]])); rr.log("strip/chunks", rr.Image(strip), static=True)
    rr.log("strip/profile", rr.LineStrips2D([np.stack([np.arange(T), 23 - 22 * prof], 1)], colors=[(255, 255, 255)], radii=0.6), static=True)
    names = ["dx", "dy", "dz", "drx", "dry", "drz", "grip"]
    for nm in names: rr.log(f"actions/{nm}/true", rr.SeriesLines(colors=[(40, 40, 40)], widths=[1.5]), static=True); rr.log(f"actions/{nm}/decoded", rr.SeriesLines(colors=[(31, 79, 209)], widths=[1.5]), static=True)
    for t in range(T):
        rr.set_time("frame", sequence=t); rr.set_time("time_s", duration=t / 10); k = seg_of[t]; s, tt = segs[k]; col = PAL[k % len(PAL)]
        rr.log("camera/image", rr.Image(np.ascontiguousarray(img[E["start"] + t])).compress(jpeg_quality=85))
        for root, p in [("manifold_input", p_in), ("manifold_enriched", p_h), ("robot", R)]:
            rr.log(f"{root}/current_chunk", rr.LineStrips3D([p[s:tt]], colors=[col], radii=0.022)); rr.log(f"{root}/now", rr.Points3D([p[t]], colors=[col], radii=0.06))
        rr.log("manifold_enriched/destination", rr.Points3D([p_h[tt - 1]], colors=[(20, 20, 20)], radii=0.07)); rr.log("manifold_enriched/remaining_move", rr.LineStrips3D([[p_h[t], p_h[tt - 1]]], colors=[(227, 73, 72)], radii=0.015))
        roll = eef[t] + scale * np.cumsum(pred[t:tt, :3], axis=0); rr.log("robot/decoded_motion", rr.LineStrips3D([np.vstack([R[t], (roll - ctr) * rscale])], colors=[(227, 73, 72)], radii=0.018))
        rr.log("strip/cursor", rr.LineStrips2D([[[t, 0], [t, 39]]], colors=[(255, 255, 255)], radii=0.8))
        for j, nm in enumerate(names): rr.log(f"actions/{nm}/true", rr.Scalars([float(act[t, j])])); rr.log(f"actions/{nm}/decoded", rr.Scalars([float(pred[t, j])]))
    print("saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6), "chunks", len(segs), "per-frame L1 (normalised) %.3f" % np.abs((pred - a_mean) / a_std - (act - a_mean) / a_std).mean(), flush=True)
print("DONE viz4", flush=True)
