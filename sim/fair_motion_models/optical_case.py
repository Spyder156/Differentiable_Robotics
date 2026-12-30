"""Publish the five measured native frames, the shifted twin and empirical regional motion distances."""
import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np

from mirror import BASE, write

ROOT = BASE / "contact"
DEST = BASE / "reader" / "optical_case"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "optical_summary.json").read_text())
    example = summary["example"]
    i, uid = example["index"], example["id"]
    with np.load(ROOT / "labels.npz") as labels:
        assert labels["id"][i] == uid
        group = str(labels["group"][i])
        split = str(labels["split"][i])
        train = labels["split"] == "train"
    cutoff = json.loads((ROOT / "source_lock.json").read_text())["group_decision_cutoff"][group]
    path = BASE.parent / "overnight_physics" / "evidence" / "data" / split / (uid + ".npz")
    with np.load(path) as stream:
        ticks = stream["ticks"]
        indices = np.searchsorted(ticks, np.arange(cutoff - 4, cutoff + 1))
        assert np.array_equal(ticks[indices], np.arange(cutoff - 4, cutoff + 1))
        cameras = [stream[k][indices] for k in ("rgb", "wrist")]
        q = stream["q"][indices]
        info = dict(id=uid, instruction=str(stream["language"]), ticks=ticks[indices].tolist(),
                    eef_mm=(np.linalg.norm(q[:,:3] - q[0,:3], axis=1)*1000).tolist(),
                    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), distances={}, files={})
    with np.load(ROOT / "sensor.npz") as stored:
        assert np.array_equal(stored["q"][i,1:], q[[0,-1]])
        index = stored["index"][i]
    for view, images in zip(("exterior", "wrist"), cameras):
        column = 0 if view == "exterior" else 1
        for row, at in ((1,0),(2,4)):
            ix = index[row,column]
            with np.load(ROOT / "packets" / f"images_{ix//256:04d}.npz") as packet:
                assert np.array_equal(packet["pixels"][ix%256],images[at])
        shifted = np.pad(images[-1], ((1,0),(1,0),(0,0)), mode="edge")[:-1,:-1]
        for j,pixels in enumerate([*images,shifted]):
            dest = DEST / f"{view}_{j}.png"
            Image.fromarray(pixels).save(dest)
            info["files"][dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    for method in ("released_dino","released_v1c"):
        f = ROOT / "encoders" / method / "features.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == summary["inputs"][method]["features.npz"]
        with np.load(f) as packet:
            assert packet["id"][i] == uid
            z = packet["features"].astype("f")
            jitter = packet["jitter"]
        per_view = {}
        for column,name in enumerate(("exterior","wrist")):
            patch = z[:,:,column,1:]
            distances = np.linalg.norm(patch[:,2]-patch[:,1],axis=-1)
            per_view[name] = dict(patches=distances[i].tolist(),source_p95=float(np.percentile(distances[train],95)),
                                  physical=float(np.linalg.norm(distances[i])),jitter=float(jitter[i,2,column,1]))
        info["distances"][method]=per_view
    write(DEST / "case.json", (json.dumps(info,indent=2,allow_nan=False)+"\n").encode())
    write(DEST / "data.js", ("window.OPTICAL_CASE="+json.dumps(info,allow_nan=False)+";\n").encode())


if __name__=="__main__":
    main()
