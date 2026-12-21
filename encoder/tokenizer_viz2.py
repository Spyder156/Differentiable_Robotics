"""One recording per demo. Layout: camera | input manifold | enriched manifold | robot hand path with current chunk and its
decoded motion | chunk strip with cursor | true vs decoded actions. Paths are scaled to a unit box and drawn thick; the
current chunk is highlighted live on every path; chunk ends are spheres. No text logs."""
import os, json, glob, math
import numpy as np, torch, torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import rerun as rr, rerun.blueprint as rrb
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_viz.py")).read().split("# ---- figures")[0])   # reuse data, model, cuts, decoded actions (defines show[], pca_in, pca_h)
NDEMO = int(os.environ.get("NDEMO", "2")); PAL = [(31, 79, 209), (227, 73, 72), (27, 158, 112), (237, 161, 0), (144, 81, 214), (11, 114, 133), (200, 120, 60), (90, 90, 90)]
def unit(p):  # scale a path to a [-1,1]^3 box
    lo, hi = p.min(0), p.max(0); return ((p - lo) / (hi - lo + 1e-9) * 2 - 1).astype(np.float32)
def pieces(cuts, T):
    return [(cuts[k], min(cuts[k + 1], T)) for k in range(len(cuts) - 1) if cuts[k] < T]
for e in show[:NDEMO]:
    E = index[e["ep"]]; T = len(e["x"]); segs = pieces(e["cuts"], T); seg_of = np.zeros(T, int)
    for k, (s, t) in enumerate(segs): seg_of[s:t] = k
    P = {"input": unit(e["p_in"]), "enriched": unit(e["p_h"])}
    eef = e["state"][:, :3]; dtrue = e["act"][:, :3]
    scale = float(np.dot(np.diff(eef, axis=0).ravel(), dtrue[:-1].ravel()) / (np.dot(dtrue[:-1].ravel(), dtrue[:-1].ravel()) + 1e-9))   # metres per unit of commanded delta, least squares
    R = unit(eef); rscale = 2.0 / (eef.max(0) - eef.min(0) + 1e-9).max()
    rr.init(f"aktok_{RUN}_ep{e['ep']}")
    bp = rrb.Blueprint(rrb.Grid(
        rrb.Spatial2DView(origin="camera", name="camera"),
        rrb.Spatial3DView(origin="manifold_input", name="input manifold: smoothed DINO (PCA-3)"),
        rrb.Spatial3DView(origin="manifold_enriched", name="enriched manifold: after mixing (PCA-3)"),
        rrb.Spatial3DView(origin="robot", name="robot: hand path, current chunk, decoded motion"),
        rrb.Spatial2DView(origin="strip", name="chunks over time (cursor = now)"),
        rrb.TimeSeriesView(origin="actions", name="actions: true (dark) vs decoded (blue)"),
        grid_columns=3), collapse_panels=True)
    RRD = os.path.join(OUT, f"demo_{e['ep']:04d}_{RUN}.rrd"); rr.save(RRD, default_blueprint=bp)
    for key, root in [("input", "manifold_input"), ("enriched", "manifold_enriched")]:
        p = P[key]; rr.log(f"{root}/path", rr.LineStrips3D([p], colors=[(150, 158, 168)], radii=0.012), static=True)
        rr.log(f"{root}/chunk_ends", rr.Points3D(p[[t for s, t in segs[:-1]]], colors=[(20, 20, 20)] * (len(segs) - 1), radii=0.035), static=True)
        rr.log(f"{root}/start", rr.Points3D([p[0]], colors=[(27, 158, 112)], radii=0.045), static=True)
    rr.log("robot/path", rr.LineStrips3D([R], colors=[(150, 158, 168)], radii=0.012), static=True)
    rr.log("robot/chunk_ends", rr.Points3D(R[[t for s, t in segs[:-1]]], colors=[(20, 20, 20)] * (len(segs) - 1), radii=0.035), static=True)
    strip = np.zeros((40, T, 3), np.uint8)
    for k, (s, t) in enumerate(segs): strip[:24, s:t] = PAL[k % len(PAL)]
    g = e["act"][:, 6] > 0; strip[28:, :] = np.where(g[None, :, None], np.array([[[30, 30, 30]]]), np.array([[[220, 220, 220]]]))   # dark = gripper closed command
    rr.log("strip/chunks", rr.Image(strip), static=True)
    names = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
    for j, n in enumerate(names):
        rr.log(f"actions/{n}/true", rr.SeriesLines(colors=[(27, 34, 48)], names=[f"{n} true"], widths=[1.5]), static=True)
        rr.log(f"actions/{n}/decoded", rr.SeriesLines(colors=[(31, 79, 209)], names=[f"{n} decoded"], widths=[1.5]), static=True)
    for t in range(T):
        rr.set_time("frame", sequence=t); rr.set_time("time_s", duration=t / 10)
        rr.log("camera/image", rr.Image(np.ascontiguousarray(img[E["start"] + t])).compress(jpeg_quality=85))
        k = seg_of[t]; s, tt = segs[k]; col = PAL[k % len(PAL)]
        for key, root in [("input", "manifold_input"), ("enriched", "manifold_enriched")]:
            p = P[key]; rr.log(f"{root}/current_chunk", rr.LineStrips3D([p[s:tt]], colors=[col], radii=0.022)); rr.log(f"{root}/now", rr.Points3D([p[t]], colors=[col], radii=0.06))
        rr.log("robot/current_chunk", rr.LineStrips3D([R[s:tt]], colors=[col], radii=0.022)); rr.log("robot/now", rr.Points3D([R[t]], colors=[col], radii=0.06))
        # decoded motion of the current chunk from the current hand position: summed decoded dxyz commands, in metres, scaled to the box
        roll = eef[t] + scale * np.cumsum(e["pred"][t:tt, :3], axis=0); roll_true = eef[t] + scale * np.cumsum(e["act"][t:tt, :3], axis=0)
        to_box = lambda q: ((q - eef.min(0)) / (eef.max(0) - eef.min(0) + 1e-9) * 2 - 1).astype(np.float32)
        if tt - t >= 2:
            rr.log("robot/decoded_motion", rr.LineStrips3D([np.vstack([R[t], to_box(roll)])], colors=[(31, 79, 209)], radii=0.016))
            rr.log("robot/true_motion", rr.LineStrips3D([np.vstack([R[t], to_box(roll_true)])], colors=[(27, 34, 48)], radii=0.010))
        rr.log("strip/cursor", rr.LineStrips2D([[[t, 0], [t, 39]]], colors=[(255, 255, 255)], radii=0.8))
        for j, n in enumerate(names):
            rr.log(f"actions/{n}/true", rr.Scalars(float(e["act"][t, j]))); rr.log(f"actions/{n}/decoded", rr.Scalars(float(e["pred"][t, j])))
    print("saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6), "chunks", len(segs), "scale m/unit %.4f" % scale, flush=True)
print("DONE viz2", flush=True)
