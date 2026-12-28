"""Measure the physical content and dimensionality of natural, full camera changes."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from pixel_protocol import digest, seal


ARMS = ("ordered", "static")
HORIZONS = (1, 4)
RIDGES = (.001, .01, .1, 1., 10.)
FRAME_ROOT = Path("/workspace/aktok/frames224")


def register(root):
    out = root / "motion_readout"
    out.mkdir(exist_ok=True)
    seal(out / "protocol.json", dict(
        program=digest(Path(__file__)), matched_cameras=ARMS, embedding_width=2304,
        design=digest(root / "inputs/design.json"), source_frame_index=digest(FRAME_ROOT / "index.json"),
        primary="Recover 100 ms hand displacement in millimetres on motor-unseen episodes from the signed difference of two exterior camera vectors. The ridge readout trains only on the 1183 familiar motor-training episodes.",
        secondary="400 ms displacement, finger aperture change, fastest source-defined decile, effective rank, maximum top-three PCA variance of centered displacements within each split.",
        selection="Per horizon and camera use validation hand-vector plus aperture squared error to select ridge from a fixed grid. All four outputs are in millimetres. Keep every eighth ending tick with a fixed episode-specific offset. Same frames in both camera arms. First unseen episode by numeric task then episode is the predetermined illustration.",
        reference="Zero displacement and the previous equally long interval of measured motion. The latter uses genuine robot feedback unavailable to the visual readout.",
        cadence="10 Hz demonstrations. No finite-rate result establishes mathematical differentiability.",
        horizons=HORIZONS, ridge=RIDGES,
    ))


def windows(design, lookup, split, horizon):
    indices, episodes = [], []
    for item in design[split]:
        e = lookup[item["id"]]
        tick = np.arange(2*horizon + e["ep"] % 8, e["T"], 8)
        indices.extend(e["start"] + tick)
        episodes.extend([e["ep"]] * len(tick))
    return np.array(indices, dtype=int), np.array(episodes, dtype=int)


def pose(q):
    jaw = np.abs(q[:, 6] - q[:, 7])
    return 1000 * np.column_stack([q[:, :3], jaw])


def basis(x):
    mu = x.mean(0, dtype=np.float64)
    x = np.asarray(x - mu, dtype=np.float32)
    cov = (x.T @ x).astype(np.float64) / (len(x) - 1)
    tr = float(np.trace(cov))
    es, vs = eigh(cov, subset_by_index=[len(cov)-3, len(cov)-1])
    return dict(top_three_variance=float(es.sum()/tr), effective_rank=float(tr**2/(cov*cov).sum()),
                top_three=list((es[::-1]/tr).astype(float))), mu, vs[:, ::-1].copy()


def errors(pred, truth, mask):
    diff = (pred - truth)[mask]
    speeds = np.linalg.norm(truth[mask, :3], axis=1)
    estimates = np.linalg.norm(pred[mask, :3], axis=1)
    corr = float(spearmanr(speeds, estimates).statistic) if len(np.unique(estimates))>1 and len(np.unique(speeds))>1 else None
    return dict(n=len(diff), hand_mm=float(np.linalg.norm(diff[:, :3],axis=1).mean()),
                aperture_mm=float(np.abs(diff[:, 3]).mean()), speed_rank_correlation=corr)


def results(root):
    design = json.loads((root / "inputs/design.json").read_text())["splits"]
    lookup = {e["ep"]:e for e in json.loads((FRAME_ROOT / "index.json").read_text())}
    state = pose(np.load(FRAME_ROOT/"all_state.npy", mmap_mode="r"))
    out = root / "motion_readout"
    report = {"source_episodes":{s:len(rows) for s,rows in design.items()}, "arms":{}, "protocol":digest(out/"protocol.json")}
    for arm in ARMS:
        enc = np.load(root / "cache" / (arm+".npy"), mmap_mode="r")
        row = report["arms"][arm] = {}
        for h in HORIZONS:
            data = {}
            for split in ("train","validation","unseen"):
                ids, eps = windows(design, lookup, split, h)
                x = enc[ids].astype("f") - enc[ids-h].astype("f")
                y = state[ids] - state[ids-h]
                prev = state[ids-h] - state[ids-2*h]
                data[split] = (x, y, prev, eps, ids)
            train_x, train_y, *_ = data["train"]
            mean_x, mean_y = train_x.mean(0,dtype=np.float64), train_y.mean(0,dtype=np.float64)
            tx = (train_x - mean_x).astype("f")
            ty = (train_y - mean_y).astype("f")
            gram = (tx.T @ tx).astype("d") / len(tx)
            eig, axes = eigh(gram)
            rhs = axes.T @ ((tx.T @ ty).astype("d") / len(tx))
            unit = np.trace(gram) / len(gram)
            vx, vy, *_ = data["validation"]
            fits = {}
            for ridge in RIDGES:
                weight = axes @ (rhs / (eig.clip(min=0)[:,None] + ridge*unit))
                pred = (vx-mean_x) @ weight + mean_y
                fits[ridge] = (float(np.square(pred-vy).mean()), weight)
            best = min(fits, key=lambda k: fits[k][0])
            w = fits[best][1]
            hand_cut = float(np.quantile(np.linalg.norm(train_y[:,:3],axis=1),.9))
            jaw_cut = float(np.quantile(np.abs(train_y[:,3]),.9))
            rec = row[str(h)] = dict(ridge=best, hand_fast_source_cut_mm=hand_cut, jaw_fast_source_cut_mm=jaw_cut, splits={})
            source_axes=axes[:, -3:][:,::-1]
            receipt = {}
            for split, (x, y, prev, eps, ids) in data.items():
                pred = (x-mean_x) @ w + mean_y
                geometry = basis(x)[0] if split!="train" else dict(top_three_variance=float(eig[-3:].sum()/eig.sum()), effective_rank=float(eig.sum()**2/(eig**2).sum()))
                grades = {}
                for name, candidate in (("vision",pred),("previous_measured",prev),("zero",np.zeros_like(pred))):
                    grades[name] = {key:errors(candidate, y, mask) for key,mask in (
                        ("all",np.ones(len(y),bool)),("fast_hand",np.linalg.norm(y[:,:3],axis=1)>hand_cut),
                        ("fast_jaw",np.abs(y[:,3])>jaw_cut))}
                rec["splits"][split] = dict(geometry=geometry, grades=grades)
                if split!="train":
                    for key,value in (("pred",pred.astype("f")),("true",y),("prev",prev),("ep",eps),("frame",ids)):
                        receipt[split+"_"+key]=value
            np.savez_compressed(out/f"{arm}_{h}_predictions.npz",**receipt)
            if h==1:
                episode=min(design["unseen"],key=lambda x:(x["task"],x["id"]))
                ep=lookup[episode["id"]]; t=ep["start"]+np.arange(ep["T"]); ft=enc[t].astype("f");d=np.diff(ft,axis=0)
                # Integrating centered source displacement axes recovers the position trajectory up to translation.
                xyz=(ft-ft[:1]) @ source_axes
                pred=(d-mean_x)@w+mean_y
                np.savez_compressed(out/f"{arm}_example.npz",episode=episode["id"],task=episode["task"],
                    projected=xyz.astype("f"),physical=state[t],predicted_delta=pred.astype("f"),source_axis_fraction=eig[-3:][::-1]/eig.sum(),
                    rgb=np.load(FRAME_ROOT/"all_img.npy",mmap_mode="r")[t[::max(1,len(t)//8)][:8]])
            print(arm,h,"unseen hand error",rec["splits"]["unseen"]["grades"]["vision"]["all"]["hand_mm"],flush=True)
    seal(out / "scores.json", report)


if __name__=="__main__":
    root=Path(sys.argv[1]);register(root)
    if "--register" not in sys.argv:
        with threadpool_limits(limits=4):
            results(root)
