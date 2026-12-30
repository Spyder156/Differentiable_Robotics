"""Publish paired, cut-synchronized OpenPI camera streams and four-component latents."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from latent import fit
from camera_media import native_views, save_pages


CASES = [
    ("object_t06_i27_nominal", "Ours succeeds", (True, False)),
    ("goal_t01_i27_nominal", "Stock succeeds", (False, True)),
    ("object_t01_i27_nominal", "Both succeed", (True, True)),
    ("10_t00_i27_nominal", "Both time out", (False, False)),
]


def trace(run, mean, components):
    latent = run["latent"].astype(np.float64)
    assert latent.shape == (int(run["steps"]), 64)
    return ((latent - mean) @ components.T).round(5).tolist()


def publish_camera(root, media, path, run, hero=None):
    steps, cuts = int(run["steps"]), run["start"]
    assert cuts[0] == 0 and np.all(np.diff(cuts) > 0) and cuts[-1] < steps
    frames, front, wrist = run["frames"], run["front"], run["wrist"]
    assert frames[0] == 0 and frames[-1] == steps and np.all(np.diff(frames) > 0)
    assert front.shape == wrist.shape == (len(frames), 64, 64, 3)
    views = {}
    pages = save_pages(media, path.stem, front, wrist)
    with native_views(root, path, run) as native:
        for key, (ticks, rgb) in native.items():
            views[key] = {**save_pages(media,path.stem+"-"+key,rgb), "frames":ticks.tolist()}
        if hero:
            hero["nativeWidths"] = {}
            for key, preview in (("front", front), ("wrist", wrist)):
                ticks, pixels = native.get(key, ([], []))
                matched = np.flatnonzero(np.asarray(ticks) == hero["tick"])
                if len(matched):
                    image = pixels[matched[0]]
                else:
                    image = preview[np.flatnonzero(frames == hero["tick"])[0]]
                hero["nativeWidths"][key] = image.shape[0]
                Image.fromarray(image).save(media / f"hero-{key}.webp", lossless=True)
            hero["nativeWidth"] = min(hero["nativeWidths"].values())
    return {
        "goal": bool(run["success"]), "steps": steps, "cuts": cuts.tolist(),
        "frames": frames.tolist(), **pages, "eyes": views,
        "camera": {"source": "Archived 64 × 64 RGB samples", "cadence":"Every 6 controls and terminal",
                   "nativeWidth":64, "verifiedWidth":256,
                   "verification":"Each 256 × 256 image matched the original complete RGB SHA-256 at that control."},
        "checkpoint": str(run["model_sha"]), "source":path.name,
        "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def collect(root):
    study = root / "feedback_repair"
    directory = study / "native/step43200_seed11"
    media = root / "project/media"
    media.mkdir(parents=True, exist_ok=True)
    sources = sorted(directory.glob("*_nominal_motion_turn_live.npz"))
    assert len(sources) == 40
    mean, components, ratios = fit(sources)
    receipt = json.loads((study / "runs/motion_turn_11/step43200.json").read_text())
    threshold = receipt["source"]["threshold"]
    result = {
        "basis": {"fit": "All 40 nominal geometric rollouts on layout 27 using seed 11, "
                         "weighted equally per control tick.", "checkpoint": receipt["sha256"],
                  "state": "Saved 64-coordinate contextual history token before queue conditioning",
                  "explained": ratios.tolist(), "explainedUnit": "fraction",
                  "signs": "Largest absolute loading on each component is positive"},
        "hero": {"caseId": CASES[0][0], "tick": 48, "front": "media/hero-front.webp",
                 "wrist": "media/hero-wrist.webp", "policy": "ours", "nativeWidth": 64},
        "cases": [],
    }
    for case, outcome, expected in CASES:
        ours_path = directory / f"{case}_motion_turn_live.npz"
        stock_path = directory / f"{case}_stock_matched_live.npz"
        fixed_path = directory / f"{case}_motion_turn_at8.npz"
        with np.load(ours_path) as ours, np.load(stock_path) as stock, np.load(fixed_path) as fixed:
            assert all(np.array_equal(ours["initial"], x["initial"]) for x in (stock, fixed))
            assert all(np.array_equal(ours["signatures"][0], x["signatures"][0]) for x in (stock, fixed))
            assert receipt["sha256"] == str(ours["model_sha"]) == str(fixed["model_sha"])
            assert (bool(ours["success"]), bool(stock["success"])) == expected
            hero = result["hero"] if case == result["hero"]["caseId"] else None
            left = publish_camera(root, media, ours_path, ours, hero)
            right = publish_camera(root, media, stock_path, stock)
            left["pc"] = trace(ours, mean, components)
            left["threshold"] = threshold
            left["score"] = [round(float(x), 6) if np.isfinite(x) else None for x in ours["scores"]]
            left["cutReasons"] = []
            for i, tick in enumerate(left["cuts"]):
                if i == 0:
                    reason = "initial"
                elif tick - left["cuts"][i - 1] == 10:
                    reason = "horizon"
                else:
                    assert ours["scores"][tick] > threshold
                    reason = "geometric"
                left["cutReasons"].append(reason)
            right["cutReasons"] = ["initial"] + ["fixed"] * (len(right["cuts"]) - 1)
            left["otherPaths"] = [{
                "case": case, "label": "Same geometric motor, fixed eight",
                "steps": int(fixed["steps"]), "goal": bool(fixed["success"]),
                "cuts": fixed["start"].tolist(), "pc": trace(fixed, mean, components),
                "alignment": "Same reset and checkpoint. Pair equal elapsed control ticks "
                             "through the shorter recorded trajectory.",
                "source": fixed_path.name, "sha256": hashlib.sha256(fixed_path.read_bytes()).hexdigest(),
            }]
            result["cases"].append({
                "id": case, "title": str(ours["instruction"]), "outcome": outcome,
                "cohort": "Measured-motion geometry vs stock OpenPI with matched action loss",
                "seed": 11, "steps": max(left["steps"], right["steps"]), "ours": left, "stock": right,
                "explained": ratios.tolist(), "rrd": f"recordings/{case}.rrd",
            })
    out = media / "replays.json"
    out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="HDD root of the fair_motion study")
    collect(parser.parse_args().root)
