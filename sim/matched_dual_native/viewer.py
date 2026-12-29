"""Build offline synchronized front/wrist native rollouts for every audited case."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

def build(root):
    dest=root/"viewer";atlas=dest/"frames";atlas.mkdir(parents=True,exist_ok=True)
    doc=json.loads((root/"native_results.json").read_text());registry={}
    for instance in doc["rows"]:
        identifier,tag=instance["id"],instance["tag"]
        sub=atlas/tag;sub.mkdir(exist_ok=True)
        sheet=sub/(identifier+".jpg")
        metadata=sub/(identifier+".json")
        if not metadata.exists():
            with np.load(root/instance["path"]) as f:
                front,wrist=f["rgb"],f["wrist_rgb"]
                assert front.shape==wrist.shape
                n,h,w,_=front.shape
                image=Image.new("RGB",(8*w*2,((n+7)//8)*h))
                for j,(a,b) in enumerate(zip(front,wrist)):
                    image.paste(Image.fromarray(np.concatenate((a,b),axis=1)),((j%8)*w*2,(j//8)*h))
                image.save(sheet,quality=83,optimize=True)
                data=dict(tag=tag,steps=int(f["steps"]),goal=str(f["task_name"]),frames=f["frames"].tolist(),
                          launches=f["launch"].tolist(),success=int(f["success"]),width=w,height=h,
                          finger=np.round(f["q"][:,6:8].sum(1),3).tolist(),actions=np.asarray(f["a"][:,6],int).tolist(),
                          reach=instance["has_native_target"],held=instance["lift"],grasp=instance["grasp"],
                          file=str(sheet.relative_to(dest)),native=instance["path"])
            metadata.write_text(json.dumps(data,separators=(",",":")))
        registry.setdefault(identifier,{})[tag]=json.loads(metadata.read_text())
    data=dest/"rollouts.js";tmp=data.with_suffix(".part")
    table={tag:{"first":stats["first"],"short":stats["first_familiar"],"long":stats["first_long"]}
           for tag,stats in doc["goals"].items()}
    tmp.write_text("window.STUDY="+json.dumps(registry,separators=(",",":"))+";\nwindow.SCORES="+
                   json.dumps(table,separators=(",",":"))+";\n")
    tmp.replace(data)
    shutil.copyfile(Path(__file__).with_name("viewer.html"),dest/"index.html")
    return len(registry)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();print(build(a.root))
