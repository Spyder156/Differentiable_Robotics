"""Show the two physically observed views, including the hidden wrist in the placebo arm."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image


def atlas(images,path):
    n,h,w,_=images.shape
    canvas=Image.new("RGB",(8*w,((n+7)//8)*h))
    for k,frame in enumerate(images):canvas.paste(Image.fromarray(frame),(k%8*w,k//8*h))
    canvas.save(path,quality=87,optimize=True)
    return [w,h]


def build(root,arm):
    base=root/"outputs"/arm;page=root/"native_view";media=page/"recordings";media.mkdir(parents=True,exist_ok=True)
    assert json.loads((root/"verified.json").read_text())["physical_rollouts"]==480
    read=lambda p:json.loads(p.read_text())
    rows=[];score=read(base/"scores.json")
    for case in read(root/"motor_protocol.json")["cases"]:
        for seed in (11,22,33):
            block=dict(**case,seed=seed);paths={}
            for mode in ("repeat","dual"):
                tag=f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}_{mode}_{seed}"
                with np.load(base/"native"/(tag+".npz"))as f:
                    tick=f["frames"].tolist();steps=int(f["steps"]);assert tick[-1]==steps
                    item=dict(success=bool(f["success"]),steps=steps,tick=tick,calls=len(f["launch"]),eligible=bool(len(f["terminals"])))
                    held=(f["grasp"][:,f["terminals"]]& (f["rise"][:,f["terminals"]]>=.025)).any(1);marks=np.flatnonzero(held)
                    item["lift"]=int(marks[0]) if len(marks) else None
                    block["name"]=str(f["task_name"])
                    for field,view in (("rgb","exterior"),("wrist_rgb","wrist")):
                        file=tag+"_"+view+".jpg"
                        item["size"]=atlas(f[field],media/file);item[view]="recordings/"+file
                    paths[mode]=item
            block["paths"]=paths;rows.append(block)
    assert len(rows)==240
    summary={group:dict(rates={v:{k:r[k]for k in ("successes","trials","eligible","held_lift_25mm")}for v,r in score["groups"][group]["rates"].items()},
                        contrast=score["groups"][group]["comparisons"]["success"]["all"])for group in ("familiar","unseen")}
    (page/"records.js").write_text("const DATA="+json.dumps(dict(arm=arm,records=rows,summary=summary),separators=(",",":"))+";\n")
    shutil.copyfile(Path(__file__).with_name("native_reader.html"),page/"index.html")
    return page


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm");a=p.parse_args();build(a.root,a.arm)
