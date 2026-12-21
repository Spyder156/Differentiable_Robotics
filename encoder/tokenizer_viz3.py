"""Rerun recordings for a tokenizer_train3 run: one demo per file. Layout: camera | input manifold (smoothed DINO, PCA-3) |
enriched manifold (after mixing, PCA-3) | robot hand path with the current chunk and its decoded motion | chunk strip with
the velocity-change profile and cursor | actions true vs decoded. All paths scaled with ONE scale per path (shape kept).
env: RUN (tokenizer3 run), NDEMO, TASK."""
import os, json, glob, math, numpy as np, torch, torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import rerun as rr, rerun.blueprint as rrb
from chunk_turns import chunk_turns
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ.get("RUN", "tok4_turns_dino"); NDEMO = int(os.environ.get("NDEMO", "2")); TASK = int(os.environ.get("TASK", "0"))
OUT = os.path.join(ROOT, "tokenizer3", RUN, "viz"); os.makedirs(OUT, exist_ok=True); dev = "cuda"; D = 256
log = json.load(open(os.path.join(ROOT, "tokenizer3", RUN, "log.json"))); CUTS = log["cuts"]; PROM = log["prom"]; W = tuple(log["W"]); SEG_LEN = log["seg_len"]; SIGMA = 4.0
FR = os.path.join(ROOT, "frames224"); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r"); index = {e["ep"]: e for e in json.load(open(os.path.join(FR, "index.json")))}
def sinus(t, periods): ang = 2 * math.pi * t[:, None] / torch.tensor(periods, device=t.device)[None]; return torch.cat([torch.sin(ang), torch.cos(ang)], 1)
TAU_P = [4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(13056, D), nn.LayerNorm(D)); self.pos = nn.Linear(10, D)
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.mix = nn.TransformerEncoder(layer, 3)
        self.tok = nn.Sequential(nn.Linear(2 * D + 1, D), nn.GELU(), nn.Linear(D, D)); self.head = nn.Sequential(nn.Linear(D + 2 * len(TAU_P), 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))
    def surface(self, x, mask): t = torch.arange(x.shape[1], device=x.device).float(); return self.mix(self.inp(x) + self.pos(sinus(t, [32.0, 64.0, 128.0, 256.0, 512.0]))[None], src_key_padding_mask=~mask)
    def tokens(self, h, cuts): return self.tok(torch.stack([torch.cat([h[s:t].mean(0), h[t - 1] - h[s], torch.tensor([math.log(t - s)], device=h.device)]) for s, t in zip(cuts[:-1], cuts[1:])]))
    def actions(self, Z, cuts):
        idx = torch.cat([torch.full((t - s,), k, device=Z.device) for k, (s, t) in enumerate(zip(cuts[:-1], cuts[1:]))]); tau = torch.cat([torch.arange(t - s, device=Z.device).float() for s, t in zip(cuts[:-1], cuts[1:])])
        return self.head(torch.cat([Z[idx], sinus(tau, TAU_P)], 1))
model = Model().to(dev); model.load_state_dict(torch.load(os.path.join(ROOT, "tokenizer3", RUN, "model.pt"))); model.eval()
# normalisation statistics: recompute exactly as in training (train = tasks >= 10 minus the 10% val split, every 7th frame)
eps = []
for f in sorted(glob.glob(os.path.join(ROOT, "frozen_feats", "episode_*.npz"))):
    z = np.load(f); eps.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), f=f))
pool = [e for e in eps if e["task"] >= 10]; _perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool)); train = [pool[i] for i in _perm[n_val:]]
def load_x(e):
    z = np.load(e["f"]); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], 1); return gaussian_filter1d(x, SIGMA, axis=0, mode="nearest"), z["actions"].astype(np.float32), z["state"]
Xm = np.concatenate([load_x(e)[0][::7] for e in train[::3]]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3   # ASSUMPTION: every 3rd training episode gives the same statistics to within noise (full set = 7 GB)
A_all = np.concatenate([load_x(e)[1] for e in train[::3]]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1
def ubox(p): p = np.asarray(p, np.float32); c = (p.max(0) + p.min(0)) / 2; s = (p.max(0) - p.min(0)).max() / 2 + 1e-9; return ((p - c) / s).astype(np.float32)   # ONE scale for all axes
PAL = [(31, 79, 209), (227, 73, 72), (27, 158, 112), (237, 161, 0), (144, 81, 214), (11, 114, 133), (200, 120, 60), (90, 90, 90)]
show = [e for e in eps if e["task"] == TASK][:NDEMO]
for e in show:
    x, act, state = load_x(e); T = len(x); E = index[e["ep"]]
    if CUTS == "turns_dino": cuts, prof, _ = chunk_turns(x, PROM, 5, W, return_profile=True)
    elif CUTS == "turns_v1b":
        zt = np.load(os.path.join(ROOT, "encoder_v1b/features_all", f"episode_{e['ep']:06d}.npz")); cuts, prof, _ = chunk_turns(gaussian_filter1d(zt["trained"].astype(np.float32), 2, axis=0, mode="nearest"), PROM, 5, W, return_profile=True)
    else: cuts = list(range(0, T, SEG_LEN)) + [T] if T % SEG_LEN else list(range(0, T + 1, SEG_LEN)); prof = chunk_turns(x, PROM, 5, W, return_profile=True)[1]
    with torch.no_grad():
        X = torch.from_numpy((x - x_mean) / x_std).float()[None].to(dev); h = model.surface(X, torch.ones(1, T, dtype=torch.bool, device=dev))[0]
        pred = model.actions(model.tokens(h, cuts), cuts).cpu().numpy() * a_std + a_mean; h = h.cpu().numpy()
    p_in = ubox(PCA(3, random_state=0).fit_transform(x)); p_h = ubox(PCA(3, random_state=0).fit_transform(h)); eef = state[:, :3]; R = ubox(eef)
    scale = float(np.dot(np.diff(eef, axis=0).ravel(), act[:-1, :3].ravel()) / (np.dot(act[:-1, :3].ravel(), act[:-1, :3].ravel()) + 1e-9)); rscale = 2.0 / ((eef.max(0) - eef.min(0)).max() + 1e-9)
    segs = list(zip(cuts[:-1], cuts[1:])); seg_of = np.zeros(T, int)
    for k, (s, t) in enumerate(segs): seg_of[s:t] = k
    rr.init(f"aktok_{RUN}_ep{e['ep']}")
    bp = rrb.Blueprint(rrb.Grid(rrb.Spatial2DView(origin="camera", name="camera"), rrb.Spatial3DView(origin="manifold_input", name="A: input manifold, smoothed DINO (PCA-3)"), rrb.Spatial3DView(origin="manifold_enriched", name="B: enriched manifold after mixing (PCA-3)"),
        rrb.Spatial3DView(origin="robot", name="robot hand path: current chunk + decoded motion (uniform scale)"), rrb.Spatial2DView(origin="strip", name=f"C: chunks ({CUTS}), velocity-change profile, cursor"), rrb.TimeSeriesView(origin="actions", name="D: actions true (dark) vs decoded from the chunk token (blue)"), grid_columns=3), collapse_panels=True)
    RRD = os.path.join(OUT, f"demo_{e['ep']:04d}_{RUN}.rrd"); rr.save(RRD, default_blueprint=bp)
    for root, p in [("manifold_input", p_in), ("manifold_enriched", p_h), ("robot", R)]:
        rr.log(f"{root}/path", rr.LineStrips3D([p], colors=[(150, 158, 168)], radii=0.012), static=True); rr.log(f"{root}/chunk_ends", rr.Points3D(p[[t for s, t in segs[:-1]]], colors=[(20, 20, 20)] * (len(segs) - 1), radii=0.035), static=True)
        rr.log(f"{root}/start", rr.Points3D([p[0]], colors=[(27, 158, 112)], radii=0.045), static=True)
    strip = np.zeros((40, T, 3), np.uint8)
    for k, (s, t) in enumerate(segs): strip[:24, s:t] = PAL[k % len(PAL)]
    g = act[:, 6] > 0; strip[28:, :] = np.where(g[None, :, None], np.array([[[30, 30, 30]]]), np.array([[[220, 220, 220]]])); rr.log("strip/chunks", rr.Image(strip), static=True)
    rr.log("strip/profile", rr.LineStrips2D([np.stack([np.arange(T), 23 - 22 * prof], 1)], colors=[(255, 255, 255)], radii=0.6), static=True)
    names = ["dx", "dy", "dz", "drx", "dry", "drz", "grip"]
    for j, nm in enumerate(names):
        rr.log(f"actions/{nm}/true", rr.SeriesLines(colors=[(40, 40, 40)], widths=[1.5]), static=True); rr.log(f"actions/{nm}/decoded", rr.SeriesLines(colors=[(31, 79, 209)], widths=[1.5]), static=True)
    for t in range(T):
        rr.set_time("frame", sequence=t); rr.set_time("time_s", duration=t / 10); k = seg_of[t]; s, tt = segs[k]; col = PAL[k % len(PAL)]
        rr.log("camera/image", rr.Image(np.ascontiguousarray(img[E["start"] + t])).compress(jpeg_quality=85))
        for root, p in [("manifold_input", p_in), ("manifold_enriched", p_h), ("robot", R)]:
            rr.log(f"{root}/current_chunk", rr.LineStrips3D([p[s:tt]], colors=[col], radii=0.022)); rr.log(f"{root}/now", rr.Points3D([p[t]], colors=[col], radii=0.06))
        roll = eef[t] + scale * np.cumsum(pred[t:tt, :3], axis=0); rr.log("robot/decoded_motion", rr.LineStrips3D([np.vstack([R[t], (roll - (eef.max(0) + eef.min(0)) / 2) * rscale])], colors=[(227, 73, 72)], radii=0.018))
        rr.log("strip/cursor", rr.LineStrips2D([[[t, 0], [t, 39]]], colors=[(255, 255, 255)], radii=0.8))
        for j, nm in enumerate(names): rr.log(f"actions/{nm}/true", rr.Scalars([float(act[t, j])])); rr.log(f"actions/{nm}/decoded", rr.Scalars([float(pred[t, j])]))
    print("saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6), "chunks", len(segs), "scale m/unit %.4f" % scale, flush=True)
print("DONE viz3", flush=True)
