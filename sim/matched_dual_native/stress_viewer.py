"""Publish all paired native displacements in an offline, synchronized camera viewer."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def images(front, wrist):
    strip = Image.new("RGB", (8 * front.shape[2] * 2, ((len(front) + 7) // 8) * front.shape[1]))
    for j, pair in enumerate(zip(front, wrist)):
        frame = Image.fromarray(np.concatenate(pair, axis=1))
        strip.paste(frame, ((j % 8) * frame.width, (j // 8) * frame.height))
    out = io.BytesIO()
    strip.save(out, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def build(root):
    score = json.loads((root / "native_scores.json").read_text())
    assert score["physical_rollouts"] == 36
    lookup = {}
    for row in score["rows"]:
        with np.load(root / row["path"]) as f:
            v = dict(photo=images(f["rgb"], f["wrist_rgb"]), w=f["rgb"].shape[2], h=f["rgb"].shape[1],
                     frames=f["frames"].tolist(), launches=f["launch"].tolist(), steps=row["steps"], success=row["success"],
                     lift=row["lift"], task=str(f["task_name"]), target=row["target"], mm=round(row["move_sign"] * 1000),
                     nominal=row["nominal_launch"], actual=row["first_postshift_launch"], sha=row["sha256"])
            lookup.setdefault(row["id"], {})[row["tag"].split("_")[1]] = v
    eligible = sorted(key for key, group in lookup.items() if group["direct"]["success"] and not group["turn"]["success"])
    assert len(eligible) == 3
    template = Path(__file__).with_name("stress_viewer.html").read_text()
    (root / "replay.html").write_text(template.replace("/*RECORDS*/", json.dumps(lookup, separators=(",", ":")))
                                      .replace("/*DEFAULT*/", json.dumps(eligible[0])))
    (root / "replay_selection.json").write_text(json.dumps(dict(shown=eligible[0], eligible=eligible,
        rule="Initially show first lexicographic displacement for which direct succeeds and geometric timing fails. The control includes every registered physical case and all three policies."), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
