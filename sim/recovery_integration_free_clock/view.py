"""Make the phase-independent recovery deployment inspectable against each measured fork."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image

def read(p):
    return json.loads(p.read_text())

def save_film(p,dest,switch_field="fork"):
    with np.load(p) as f:
        times=f["frames"].tolist();name=p.parent.name+"_"+p.stem+".webp";target=dest/"frames"/name
        if not target.exists():
            sheet=Image.new("RGB",(64*8,128*((len(times)+7)//8)))
            for k,(a,b) in enumerate(zip(f["rgb"],f["wrist"])):
                x=(k%8)*64;y=(k//8)*128
                for im,dy in ((a,0),(b,64)):sheet.paste(Image.fromarray(im).resize((64,64)),(x,y+dy))
            sheet.save(target,format="WEBP",lossless=True,method=1)
        return dict(times=times,src="frames/"+name,goal=int(f["success"]),switch=int(f[switch_field]),steps=int(f["steps"]),
                    calls=len(f["launch"]),instruction=str(f["instruction"]))
def main(root):
    base=root/"phase_grid";dest=root/"reader/phase-grid";(dest/"frames").mkdir(parents=True,exist_ok=True)
    spec=read(base/"protocol.json");choices={r["id"]:r for r in read(base/"fit/test_decisions.json")["rows"]}
    study=read(base/"fit/scores.json")["statistics"]["all"];cases=[]
    for r in spec["rows"]:
        if r["split"]!="test":continue
        rid=r["id"];methods={}
        for method in ["carry","signed","direct",*[f"tick_{t}" for t in spec["grid"]]]:
            parent=base/"live/test" if method in ("signed","direct") else base/"test"
            methods[method]=save_film(parent/method/(rid+".npz"),dest)
        cases.append(dict(id=rid,task=r["task_name"],mode=r["mode"],methods=methods,choices=choices[rid]["methods"]))
    payload=dict(grid=spec["grid"],cases=cases,goals={k:study[k]["completed"] for k in ("carry","signed","direct","hindsight")},
                 implementation=read(base/"live_summary.json")["summary"])
    (dest/"data.js").write_text("window.FIVE="+json.dumps(payload,separators=(",",":"))+";\n")
    shutil.copyfile(Path(__file__).with_name("view.html"),dest/"index.html")
if __name__=="__main__":main(Path(sys.argv[1]))
