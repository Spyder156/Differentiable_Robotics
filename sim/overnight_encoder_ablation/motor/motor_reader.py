"""Build a local, four-way replay for every matched task, initialization, and motor seed."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def film(source, dest):
    with np.load(source) as data:
        rgb = data["rgb"]
        ticks = data["frames"].tolist()
        assert len(rgb) == len(ticks) and ticks[0] == 0
        h, w = rgb.shape[1:3]
        cols = 8
        strip = Image.new("RGB", (cols*w, ((len(rgb)+cols-1)//cols)*h))
        for index, frame in enumerate(rgb):
            strip.paste(Image.fromarray(frame), (index%cols*w, index//cols*h))
        strip.save(dest, quality=88, optimize=True)
        launch = data["launch"]
        subject = data["terminals"]
        held = (data["grasp"] & (data["rise"] >= .025))[:,subject]
        event = np.flatnonzero(held.any(1))
        return dict(path="films/"+dest.name, ticks=ticks, w=w, h=h, cols=cols,
                    success=bool(data["success"]), lift=int(event[0]) if len(event) else None,
                    eligible=bool(len(subject)), calls=len(launch), steps=int(data["steps"]),
                    instruction=str(data["task_name"]), start=data["start"].tolist())


def build(root):
    page = root / "motor_view"
    films = page / "films"
    films.mkdir(exist_ok=True, parents=True)
    read = lambda path:json.loads(path.read_text())
    source = Path(__file__).parent
    primal = read(root / "motor_scores.json")
    cross = read(root / "camera_precision/scores.json")
    assert primal["complete"] and cross["complete"]
    starts = read(root / "motor_protocol.json")["cases"]
    group = {}
    for arm in ("ordered", "static"):
        rate = primal["groups"]["familiar"]["rates"][arm]
        gain = cross["groups"]["familiar"]["arms"][arm]
        gs = gain["paired"]["success"]["all"]
        group[arm] = dict(bf16=rate["successes"], fp32=gain["rates"]["fp32"]["successes"],
                          trials=rate["trials"], interval=gs["task_cluster_ci95"],
                          long={m:cross["groups"]["unseen"]["arms"][arm]["rates"][m]["successes"] for m in ("bf16","fp32")})
    audits = {(a["arm"],a["suite"],a["task"],a["init"],a["seed"]):a for a in read(root/"camera_precision/prefixes.json")}
    rows = []
    for case in starts:
        for seed in (11, 22, 33):
            prefix = f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}_"
            rec = dict(**case, seed=seed, recordings=[], audits={})
            for arm in ("ordered", "static"):
                for mode in ("bf16","fp32"):
                    tag = f"{arm}_{seed}" if mode=="bf16" else f"{arm}_fp32_{seed}"
                    base = root/arm if mode=="bf16" else root/"camera_precision"/arm
                    stem = prefix+tag
                    rec["recordings"].append(film(base/"native"/(stem+".npz"),films/(stem+".jpg")))
                audit = audits[arm,case["suite"],case["task"],case["init"],seed]
                rec["audits"][arm] = {k:audit[k] for k in ("first_different_applied_tick","first_different_proposal_tick","shared_inputs_median_motor_standardized_feature_rms","shared_prefix_q_equal","shared_prefix_front_equal","start_equal")}
            rec["common_start"] = all(r["start"]==rec["recordings"][0]["start"] for r in rec["recordings"])
            for r in rec["recordings"]:del r["start"]
            rows.append(rec)
    payload = dict(rows=rows,groups=group,contrasts=primal["groups"]["familiar"]["contrasts"]["success"]["all"])
    (page/"evidence.js").write_text("const EVIDENCE="+json.dumps(payload,separators=(",",":"))+";\n")
    shutil.copyfile(source/"motor_reader.html",page/"index.html")
    assert len(rows)==240 and len(list(films.glob("*.jpg")))==960


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    build(parser.parse_args().root)
