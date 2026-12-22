"""Rerun recordings of closed-loop episodes (from pi05_hybrid_eval.py RECORD=1 npz): one file per episode.
Layout: third-person camera | wrist camera | enriched manifold z_t (PCA-3 of this episode) with the current move's destination
and the remaining displacement | robot hand path with the current move | move strip (colour per move, gripper bar, arrival ratio)
| actions. Success and task sentence in the view names. Paths use one scale for all axes."""
import os, sys, glob, numpy as np
from sklearn.decomposition import PCA
import rerun as rr, rerun.blueprint as rrb
SRC = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
PAL = [(31, 79, 209), (227, 73, 72), (27, 158, 112), (237, 161, 0), (144, 81, 214), (11, 114, 133), (200, 120, 60), (90, 90, 90)]
def ubox(p): p = np.asarray(p, np.float32); c = (p.max(0) + p.min(0)) / 2; s = (p.max(0) - p.min(0)).max() / 2 + 1e-9; return ((p - c) / s).astype(np.float32)
for f in sorted(glob.glob(os.path.join(SRC, "*.npz"))):
    z = np.load(f); T = len(z["img"]); task = str(z["task"]); ok = bool(z["success"]); Z = z["z"].astype(np.float32); ZE = z["zend"].astype(np.float32); K = z["chunk"]; eef = z["state"][:, :3]; act = z["action"]
    pca = PCA(3, random_state=0).fit(np.concatenate([Z, ZE])); P = pca.transform(Z); PE = pca.transform(ZE); allp = np.concatenate([P, PE]); c = (allp.max(0) + allp.min(0)) / 2; s = (allp.max(0) - allp.min(0)).max() / 2 + 1e-9
    P = ((P - c) / s).astype(np.float32); PE = ((PE - c) / s).astype(np.float32); R = ubox(eef); name = os.path.basename(f)[:-4]
    rr.init(f"hybrid_{name}")
    bp = rrb.Blueprint(rrb.Grid(rrb.Spatial2DView(origin="camera", name=f"{'SUCCESS' if ok else 'FAIL'} in {T} steps: {task}"), rrb.Spatial2DView(origin="wrist", name="wrist camera"),
        rrb.Spatial3DView(origin="manifold", name="enriched manifold z_t (PCA-3): path, current move, destination (black), remaining displacement (red)"), rrb.Spatial3DView(origin="robot", name="robot hand path (uniform scale), current move"),
        rrb.Spatial2DView(origin="strip", name="moves over time (colour per move), gripper (dark = closed), white = distance to destination / move length"), rrb.TimeSeriesView(origin="actions", name="executed actions"), grid_columns=3), collapse_panels=True)
    RRD = os.path.join(OUT, f"{name}.rrd"); rr.save(RRD, default_blueprint=bp)
    rr.log("manifold/path", rr.LineStrips3D([P], colors=[(150, 158, 168)], radii=0.012), static=True); rr.log("robot/path", rr.LineStrips3D([R], colors=[(150, 158, 168)], radii=0.012), static=True)
    ends = [t for t in range(1, T) if K[t] != K[t - 1]]; rr.log("manifold/move_ends", rr.Points3D(P[ends], colors=[(20, 20, 20)] * len(ends), radii=0.03), static=True) if ends else None; rr.log("robot/move_ends", rr.Points3D(R[ends], colors=[(20, 20, 20)] * len(ends), radii=0.03), static=True) if ends else None
    strip = np.zeros((40, T, 3), np.uint8)
    for t in range(T): strip[:22, t] = PAL[int(K[t]) % len(PAL)]
    g = act[:, 6] > 0; strip[26:31, :] = np.where(g[None, :, None], np.array([[[30, 30, 30]]]), np.array([[[220, 220, 220]]])); rr.log("strip/moves", rr.Image(strip), static=True)
    arr = np.clip(z["arrive"], 0, 1.2) / 1.2; rr.log("strip/arrival", rr.LineStrips2D([np.stack([np.arange(T), 39 - 8 * arr], 1)], colors=[(255, 255, 255)], radii=0.6), static=True)
    names = ["dx", "dy", "dz", "drx", "dry", "drz", "grip"]
    for nm in names: rr.log(f"actions/{nm}", rr.SeriesLines(colors=[(31, 79, 209)], widths=[1.5]), static=True)
    for t in range(T):
        rr.set_time("frame", sequence=t); rr.set_time("time_s", duration=t / 20); k = int(K[t]); col = PAL[k % len(PAL)]; s0 = int(np.argmax(K == k)); e0 = int(T - np.argmax(K[::-1] == k))
        rr.log("camera/image", rr.Image(np.ascontiguousarray(z["img"][t])).compress(jpeg_quality=80)); rr.log("wrist/image", rr.Image(np.ascontiguousarray(z["wrist"][t])).compress(jpeg_quality=80))
        rr.log("manifold/current_move", rr.LineStrips3D([P[s0:min(e0, t + 1)]], colors=[col], radii=0.022)); rr.log("manifold/now", rr.Points3D([P[t]], colors=[col], radii=0.05)); rr.log("manifold/destination", rr.Points3D([PE[t]], colors=[(20, 20, 20)], radii=0.06)); rr.log("manifold/remaining", rr.LineStrips3D([[P[t], PE[t]]], colors=[(227, 73, 72)], radii=0.015))
        rr.log("robot/current_move", rr.LineStrips3D([R[s0:min(e0, t + 1)]], colors=[col], radii=0.022)); rr.log("robot/now", rr.Points3D([R[t]], colors=[col], radii=0.05))
        rr.log("strip/cursor", rr.LineStrips2D([[[t, 0], [t, 39]]], colors=[(255, 255, 255)], radii=0.8))
        for j, nm in enumerate(names): rr.log(f"actions/{nm}", rr.Scalars([float(act[t, j])]))
    print("saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6), "steps", T, "moves", int(K.max()) + 1, "SUCCESS" if ok else "fail", flush=True)
print("DONE rerun_hybrid")
