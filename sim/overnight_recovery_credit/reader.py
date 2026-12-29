"""Build an offline viewer for measured carry and retry futures and the exact gate."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image


def atlas(buffer,path):
    n, h, w, _ = buffer.shape
    sheet=Image.new("RGB",(8*w,((n+7)//8)*h))
    for i,img in enumerate(buffer):sheet.paste(Image.fromarray(img),(i%8*w,i//8*h))
    sheet.save(path,quality=83,method=4)
    return path.name


def build(root):
    directory=root/"encoder_ablation/recovery_credit";source=root/"evidence/recovery"
    assert (directory/"verified.json").is_file()
    meta=json.loads((directory/"trace.json").read_text())
    with (directory/"trace.npz").open("rb")as f:assert hashlib.file_digest(f,"sha256").hexdigest()==meta["file"]
    dest=directory/"reader";media=dest/"movies";media.mkdir(parents=True,exist_ok=True)
    roster=json.loads((directory/"rows.json").read_text())
    pred=json.loads((directory/"predictions.json").read_text())
    score=json.loads((directory/"scores.json").read_text()); records=[]
    with np.load(directory/"trace.npz") as tr:
        for j,case in enumerate(roster[60:],60):
            key=case["id"].split("/",1)[1];row=dict(**case)
            arms={}
            for mode in ("carry","decision"):
                with np.load(source/"branches/test"/(key+"_"+mode+".npz"))as f:
                    n=int(f["terminal_tick"]);ix=f["frames"]
                    assert ix[-1]==n
                    obj=int(f["truth_target"]);height=f["truth_positions"][:,obj,2]-f["truth_z0"][obj]
                    arms[mode]=dict(goal=bool(f["goal"]),tick=ix.tolist(),end=n,held=f["truth_grasp"][:,obj][ix].astype(int).tolist(),
                        lift_mm=(height[ix]*1000).round().astype(int).tolist(),
                        jaw_mm=(1000*np.abs(f["q"][ix,6:8]).sum(axis=1)).round().astype(int).tolist(),
                        rgb=atlas(f["rgb"],media/(key+"_"+mode+"_rgb.webp")),wrist=atlas(f["wrist"],media/(key+"_"+mode+"_wrist.webp")))
            row["branches"]=arms; heads={}
            for kind in ("turn","direct"):
                collection=[]
                for seed in (11,22,33):
                    name=f"{kind}_adapted_{seed}"
                    raw=tr[name+"_feature"][j]*tr[name+"_weight"]
                    score0=float(raw.sum()+tr[name+"_bias"])
                    collection.append(dict(seed=seed,utility=score0,bias=float(tr[name+"_bias"]),
                                        contributions=[float(x) for x in raw.round(7)]))
                avg=float(pred[kind+"/adapted"][j])
                assert abs(np.mean([c["utility"] for c in collection])-avg)<2e-5
                heads[kind]=dict(prediction=avg,seeds=collection,branch="decision" if avg>0 else "carry")
            row["heads"]=heads;records.append(row)
    summary={k:{z:v[z] for z in ("goals","calls","n","gains","losses","blind_matched_expected")}
             for k,v in score["rates"]["all"].items()}
    data=dict(cases=records,summary=summary,source_cases=60,test_cases=180)
    (dest/"records.js").write_text("const STUDY="+json.dumps(data,separators=(",",":"))+";\n")
    shutil.copy(Path(__file__).with_name("reader.html"),dest/"index.html")
    print(len(records),len(list(media.glob("*.webp"))))


if __name__=="__main__":build(Path(sys.argv[1]))

