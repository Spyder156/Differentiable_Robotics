"""Pair true motion and a same-image optical intervention within every registered camera tape."""
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from contact_intervals import boot
from mirror import BASE, write

SOURCE = BASE / "contact"
DEST = BASE / "reader"
METHODS = ("released_dino", "released_v1c")
NAMES = ("Released DINO", "Original INERTIA")
SPLITS = ("newlayout", "newtask")
REGIONS = ("Exterior patches", "Exterior CLS", "Wrist patches", "Wrist CLS")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def effective_rank(x):
    x = x - x.mean(axis=0)
    spectrum = np.linalg.svd(x, compute_uv=False) ** 2
    probability = spectrum[spectrum > 0] / spectrum.sum()
    return float(np.exp(-(probability * np.log(probability)).sum()))


def image(index):
    with np.load(SOURCE / "packets" / f"images_{index // 256:04d}.npz") as packet:
        return packet["pixels"][index % 256]


def main():
    with np.load(SOURCE / "labels.npz") as rows:
        labels = {k: rows[k] for k in ("id", "task_name", "group", "split")}
    with np.load(SOURCE / "sensor.npz") as source:
        index, q = source["index"], source["q"]
        assert np.array_equal(source["id"], labels["id"])
    groups = labels["group"]
    tasks = labels["task_name"]
    ids = labels["id"]
    candidates = np.flatnonzero(labels["split"] == "newtask")
    chosen = min(candidates, key=lambda i: hashlib.sha256(("fair-camera-example-v1/" + str(ids[i])).encode()).digest())
    results, raw, checks, utility = {}, {}, {}, {}
    for method in METHODS:
        root = SOURCE / "encoders" / method
        with np.load(root / "features.npz") as data:
            assert np.array_equal(data["id"], ids)
            z = data["features"].astype(np.float32)
            jitter = data["jitter"]
        checks[method] = {name: sha(root / name) for name in ("features.npz", "scores.json", "method.json", "pca.json")}
        receipt = json.loads((root / "scores.json").read_text())
        utility[method] = {split:receipt["readout"]["vision"]["splits"][split]["pair"] for split in SPLITS}
        for view, region, name in ((0, 1, REGIONS[0]), (0, 0, REGIONS[1]), (1, 1, REGIONS[2]), (1, 0, REGIONS[3])):
            feature = z[:, :, view, slice(1,None) if region else slice(0,1)].reshape(len(z), 3, -1)
            motion = np.linalg.norm(feature[:, 2] - feature[:, 1], axis=1)
            optical = jitter[:, 2, view, region]
            # Per-coordinate float16 rounding can move the archived motion endpoints. The triangle
            # inequality bounds any resulting distance error using the larger adjacent half-ULP.
            round_radius = np.zeros(len(z), dtype=np.float32)
            for t in (1, 2):
                half = feature[:, t].astype(np.float16)
                lower = np.nextafter(half, np.float16(-np.inf)).astype(np.float32)
                upper = np.nextafter(half, np.float16(np.inf)).astype(np.float32)
                tolerance = 0.5 * np.maximum(feature[:, t] - lower, upper - feature[:, t])
                round_radius += np.linalg.norm(tolerance, axis=1)
            binary = (motion > optical).astype(float)
            raw[method, name] = (binary, float(motion[chosen]), float(optical[chosen]))
            for split in SPLITS:
                sel = labels["split"] == split
                item = results.setdefault(split, {}).setdefault(name, {})
                task_result = {}
                for task in np.unique(tasks[sel]):
                    hit = binary[sel & (tasks == task)]
                    task_result[str(task)] = dict(n=len(hit), higher=int(hit.sum()))
                ref = ("exterior" if view == 0 else "wrist") + ("_patch_all" if region else "_cls_all")
                assert abs(binary[sel].mean() - receipt["jitter"][split][ref]["probability_real_exceeds_shift"]) < 1e-10
                item[method] = dict(n=int(sel.sum()), higher=int(binary[sel].sum()), task_detail=task_result,
                                    higher_fraction=float(binary[sel].mean()), task_interval=boot(binary[sel], tasks[sel]),
                                    ties_possible_from_fp16_archive=int((np.abs(motion[sel]-optical[sel]) <= round_radius[sel]).sum()),
                                    guaranteed_higher_with_unrounded_motion=int((motion[sel]-round_radius[sel] > optical[sel]).sum()),
                                    possible_higher_with_unrounded_motion=int((motion[sel]+round_radius[sel] > optical[sel]).sum()),
                                    effective_rank_within_last_frame=effective_rank(feature[sel, 2]),
                                    effective_rank_of_four_tick_displacements=effective_rank(feature[sel, 2]-feature[sel, 1]))
    for split in SPLITS:
        sel = labels["split"] == split
        for name in REGIONS:
            delta = raw[METHODS[1],name][0][sel] - raw[METHODS[0],name][0][sel]
            results[split][name]["paired_v1c_minus_dino"] = dict(
                percentage_points=float(100*delta.mean()), v1c_only=int((delta>0).sum()), dino_only=int((delta<0).sum()),
                task=boot(delta, tasks[sel]), scene=boot(delta, groups[sel]),
                task_points={str(t):float(100*delta[tasks[sel]==t].mean()) for t in np.unique(tasks[sel])})
    summary = dict(inputs=checks, measured="Original exterior and wrist RGB. The causal four-control change from t−4 to t uses archived FP16 features. The optical control translates the identical t image +1 horizontal/+1 vertical native pixel at 128 px using replicated edges, prior to common 112-px bicubic resize. Its source-projected distance is measured before the FP16 archive roundtrip. Both encoders use BF16 camera arithmetic; absolute distances have model-specific units. No temporal smoothing is applied. Each comparison uses 16×32 regional or 1×32 global coordinates.",
                   unit="All 870 and 400 episodes are included; each physical command group has five perturbation siblings. 5,000 bootstrap draws cluster by either instruction or group. These previously used recordings characterize a frozen encoder.",
                   example=dict(id=str(ids[chosen]), index=int(chosen), selection="Lowest SHA256(fair-camera-example-v1/ + id) among the four previously held instructions", 
                                end_effector_mm=float(1000*np.linalg.norm(q[chosen,2,:3]-q[chosen,1,:3])),
                                camera_distances={m:dict(four_control=raw[m,REGIONS[0]][1],same_frame_shift=raw[m,REGIONS[0]][2]) for m in METHODS}),
                   retained_source_pca={m:json.loads((SOURCE/"encoders"/m/"pca.json").read_text()) for m in METHODS},
                   image_only_opposed_grasp_utility=utility, results=results)
    write(SOURCE/"optical_summary.json", (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode())
    figure, axes = plt.subplot_mosaic([["past","latest","shift"],["rate","rate","rate"]], figsize=(10,6.8),
                                    gridspec_kw={"height_ratios":[1.0,.83]}, layout="constrained")
    frame=image(index[chosen,2,0]); shifted=np.pad(frame,((1,0),(1,0),(0,0)),mode="edge")[:-1,:-1]
    for key,im,title in (("past",image(index[chosen,1,0]),"Physical observation · t − 4"),("latest",frame,"Physical observation · t"),("shift",shifted,"Same t · shifted +1 px in x and y")):
        ax=axes[key];ax.imshow(im,interpolation="nearest");ax.set_title(title,fontsize=10,loc="left");ax.axis("off")
    ax=axes["rate"];levels=np.arange(4)
    for offset,color,method,label in zip((-.13,.13),("#b15e3b","#137d72"),METHODS,NAMES):
        values=[results["newtask"][key][method] for key in REGIONS]
        avg=np.array([100*r["higher_fraction"] for r in values]);bounds=np.array([r["task_interval"]["interval_pp"] for r in values]).T
        ax.errorbar(avg,levels+offset,xerr=np.maximum(0,[avg-bounds[0],bounds[1]-avg]),fmt="o",color=color,capsize=3,label=label)
    ax.set(yticks=levels,yticklabels=REGIONS,xlim=(0,103),xlabel="Episodes where four observed controls move the embedding farther than the optical shift (%)")
    ax.invert_yaxis();ax.grid(axis="x",alpha=.23);ax.spines[['top','right']].set_visible(False);ax.legend(loc="lower left",ncol=2,fontsize=9)
    figure.suptitle("Can the camera distinguish robot motion from a one-pixel image shift?",fontsize=15,weight="bold")
    figure.text(.01,-.035,"400 historical episodes · four held instructions · intervals resample instructions · 20 Hz native simulation",fontsize=9)
    for ext in ("pdf","png"):
        figure.savefig(DEST/f"optical.{ext}",dpi=170,bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
