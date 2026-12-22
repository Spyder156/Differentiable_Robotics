"""Rerun recording of one closed-loop episode of OUR stack with every stage in motion (from sim_eval.py FULLREC=1 npz):
camera | wrist | A: encoder features in motion (PCA-3 of the causal EMA DINO features) | B: mixed embedding z_t in motion with the
current move, its destination (black) and the remaining displacement (red) | robot hand path with the current move | move strip with
gripper and the distance-to-destination trace | executed actions. Paths are drawn progressively (only what the robot has seen so far),
so nothing in the view uses the future. One scale per path."""
import os, sys, glob, numpy as np
from sklearn.decomposition import PCA
import rerun as rr, rerun.blueprint as rrb
SRC = sys.argv[1]; OUT = sys.argv[2]; LABEL = sys.argv[3] if len(sys.argv) > 3 else ""; os.makedirs(OUT, exist_ok=True)
PAL = [(31, 79, 209), (227, 73, 72), (27, 158, 112), (237, 161, 0), (144, 81, 214), (11, 114, 133), (200, 120, 60), (90, 90, 90)]
def ubox(p): p = np.asarray(p, np.float32); c = (p.max(0) + p.min(0)) / 2; s = (p.max(0) - p.min(0)).max() / 2 + 1e-9; return ((p - c) / s).astype(np.float32)
for f in sorted(glob.glob(os.path.join(SRC, "*.npz"))):
    z = np.load(f); T = len(z["img"]); task = str(z["task"]); ok = bool(z["success"]); Z = z["z"].astype(np.float32); ZE = z["zend"].astype(np.float32); K = z["move"]; eef = z["state"][:, :3]; act = z["action"]; F = z["feat"].astype(np.float32)
    A = ubox(PCA(3, random_state=0).fit_transform(F))
    pca = PCA(3, random_state=0).fit(np.concatenate([Z, ZE])); P = pca.transform(Z); PE = pca.transform(ZE); allp = np.concatenate([P, PE]); c = (allp.max(0) + allp.min(0)) / 2; sc = (allp.max(0) - allp.min(0)).max() / 2 + 1e-9
    P = ((P - c) / sc).astype(np.float32); PE = ((PE - c) / sc).astype(np.float32); R = ubox(eef); name = os.path.basename(f)[:-4]
    rr.init(f"{LABEL}_{name}")
    bp = rrb.Blueprint(rrb.Grid(rrb.Spatial2DView(origin="camera", name=f"{'SUCCESS' if ok else 'FAIL'} in {T} steps: {task}"), rrb.Spatial2DView(origin="wrist", name="wrist camera (not used by this stack)"),
        rrb.Spatial3DView(origin="encoder", name="A: encoder features in motion (causal EMA of frozen DINO, PCA-3)"), rrb.Spatial3DView(origin="mixed", name="B: mixed embedding z_t with language (PCA-3): current move, destination (black), remaining displacement (red)"),
        rrb.Spatial3DView(origin="robot", name="robot hand path (uniform scale), current move"), rrb.Spatial2DView(origin="strip", name="moves over time; gripper (dark = closed); white = distance to destination / move length"), rrb.TimeSeriesView(origin="actions", name="executed actions"), grid_columns=4), collapse_panels=True)
    RRD = os.path.join(OUT, f"{name}.rrd"); rr.save(RRD, default_blueprint=bp)
    strip = np.zeros((40, T, 3), np.uint8)
    for t in range(T): strip[:22, t] = PAL[int(K[t]) % len(PAL)]
    g = act[:, 6] > 0; strip[26:31, :] = np.where(g[None, :, None], np.array([[[30, 30, 30]]]), np.array([[[220, 220, 220]]])); rr.log("strip/moves", rr.Image(strip), static=True)
    arr = np.clip(z["arrive"], 0, 1.2) / 1.2; rr.log("strip/arrival", rr.LineStrips2D([np.stack([np.arange(T), 39 - 8 * arr], 1)], colors=[(255, 255, 255)], radii=0.6), static=True)
    names = ["dx", "dy", "dz", "drx", "dry", "drz", "grip"]
    for nm in names: rr.log(f"actions/{nm}", rr.SeriesLines(colors=[(31, 79, 209)], widths=[1.5]), static=True)
    for t in range(T):
        rr.set_time("frame", sequence=t); rr.set_time("time_s", duration=t / 20); k = int(K[t]); col = PAL[k % len(PAL)]; s0 = int(np.argmax(K == k))
        rr.log("camera/image", rr.Image(np.ascontiguousarray(z["img"][t])).compress(jpeg_quality=80)); rr.log("wrist/image", rr.Image(np.ascontiguousarray(z["wrist"][t])).compress(jpeg_quality=80))
        if t >= 1: rr.log("encoder/path_so_far", rr.LineStrips3D([A[:t + 1]], colors=[(150, 158, 168)], radii=0.012)); rr.log("mixed/path_so_far", rr.LineStrips3D([P[:t + 1]], colors=[(150, 158, 168)], radii=0.012)); rr.log("robot/path_so_far", rr.LineStrips3D([R[:t + 1]], colors=[(150, 158, 168)], radii=0.012))
        rr.log("encoder/now", rr.Points3D([A[t]], colors=[col], radii=0.05))
        rr.log("mixed/current_move", rr.LineStrips3D([P[s0:t + 1]], colors=[col], radii=0.022)); rr.log("mixed/now", rr.Points3D([P[t]], colors=[col], radii=0.05)); rr.log("mixed/destination", rr.Points3D([PE[t]], colors=[(20, 20, 20)], radii=0.06)); rr.log("mixed/remaining", rr.LineStrips3D([[P[t], PE[t]]], colors=[(227, 73, 72)], radii=0.015))
        rr.log("robot/current_move", rr.LineStrips3D([R[s0:t + 1]], colors=[col], radii=0.022)); rr.log("robot/now", rr.Points3D([R[t]], colors=[col], radii=0.05))
        rr.log("strip/cursor", rr.LineStrips2D([[[t, 0], [t, 39]]], colors=[(255, 255, 255)], radii=0.8))
        for j, nm in enumerate(names): rr.log(f"actions/{nm}", rr.Scalars([float(act[t, j])]))
    print("saved", RRD, "%.1f MB" % (os.path.getsize(RRD) / 1e6), "steps", T, "moves", int(K.max()) + 1, "SUCCESS" if ok else "fail", flush=True)
print("DONE rerun_episode")
