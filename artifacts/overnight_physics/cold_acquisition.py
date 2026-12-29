"""Pair motor exposure on the same physical state, including an actual wrong-object lift."""
import argparse
import base64
import collections
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(row):
    if row["success"]:return "Task complete"
    if not row["has_subject"]:return "Fixture task unfinished"
    if row["lift"]:return "Target lifted, goal unfinished"
    if row["grasp"]:return "Target grasped, no held lift"
    if row["contact"]:return "Target touched, no grasp"
    return "No contact with the target"


def paired_lift(root, row):
    path=root/row["relpath"]
    with np.load(path) as z:
        pixels=z["rgb"]
        h,w=pixels.shape[1:3]
        cols=8
        sheet=Image.new("RGB",(cols*w,(len(pixels)+cols-1)//cols*h))
        for i,im in enumerate(pixels):sheet.paste(Image.fromarray(im),(i%cols*w,i//cols*h))
        data=io.BytesIO()
        sheet.save(data,"WEBP",quality=85,method=3)
        valid=z["grasp"] & (z["rise"]>=.025)
        held=[[str(z["objects"][k]) for k in np.flatnonzero(a)] for a in valid]
        return dict(film=base64.b64encode(data.getvalue()).decode(),rows=h,cols=cols,width=w,
                    archive=path.name,sha256=digest(path),start=z["start"].tolist(),
                    ticks=z["frames"].tolist(),held=held,target=z["objects"][z["terminals"]].tolist(),
                    launches=z["launch"].tolist(),steps=int(z["steps"]),success=bool(z["success"]),
                    q=z["q"].tolist(),u=z["a"].tolist())


def build(study, panel):
    root=study/"short_holdout"
    folder=root/f"seed_panel_{panel}"
    rows=json.loads((folder/"rows.json").read_text())
    stats=json.loads((folder/"scores.json").read_text())
    assert len(rows)==stats["matched_raw_digests"]==240*panel
    assert not stats["prefix_failures"] and not stats["cross_exposure_start_mismatches"]
    index={(r["suite"],r["task"],r["seed"],r["arm"],r["exposure"]):r for r in rows}
    assert len(index)==len(rows)
    arms=["fixed_fixed","direct_dynamic","turn_dynamic","turn_fixed"]
    counts={}
    for arm in arms:
        groups={}
        for exposure in ("familiar","unseen"):
            group=[r for r in rows if r["arm"]==arm and r["exposure"]==exposure]
            groups[exposure]={"whole":dict(collections.Counter(stage(r) for r in group)),
                              "eligible":sum(r["has_subject"] for r in group),
                              "other_lift_no_target_lift":sum(r["has_subject"] and r["other_lift"] and not r["lift"] for r in group)}
            assert sum(groups[exposure]["whole"].values())==30*panel
        counts[arm]=groups
    # Observed example from the primary seed, fixed before the second seed outcome.
    chosen=[r for r in rows if r["arm"]=="turn_dynamic" and r["exposure"]=="unseen" and r["seed"]==11 and
            r["instruction"]=="pick up the tomato sauce and place it in the basket"]
    assert len(chosen)==1
    row=chosen[0]
    twin=index[row["suite"],row["task"],row["seed"],row["arm"],"familiar"]
    pair=[paired_lift(root,c) for c in (twin,row)]
    assert pair[0]["start"]==pair[1]["start"] and twin["success"] and row["other_lift"] and not row["lift"]
    assert any("milk_1" in q for q in pair[1]["held"])
    native_digests=json.loads((folder/"raw_sha256.json").read_text())
    assert all(native_digests[r["relpath"]]==p["sha256"] for r,p in zip((twin,row),pair))
    data=dict(arms=arms,counts=counts,tasks=30,seeds=stats["seeds"],trial=row["instruction"],
              pair=pair,roster=digest(folder/"rows.json"))
    template=Path(__file__).with_name("cold_acquisition.html").read_text()
    out=study/"reader"
    (out/"instruction-transfer.html").write_text(template.replace("/*DATA*/null",json.dumps(data,separators=(",",":"))))
    (folder/"acquisition_summary.json").write_text(json.dumps(dict(seeds=stats["seeds"],counts=counts,
        example=[{"file":v["archive"],"sha256":v["sha256"]} for v in pair],roster=data["roster"]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("--panel",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    build(a.study,a.panel)

