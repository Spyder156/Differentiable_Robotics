"""Display sealed clock decisions alongside the actual futures those decisions select."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image

def main(root):
    result=json.loads((root/"transfer/summary.json").read_text())["results"]
    records={motor:{r["id"]:r for r in data["rows"]} for motor,data in result.items()}
    official=json.loads((root/"reader/foundation-recovery/data.js").read_text().removeprefix("window.STUDY=").rstrip(";\n"))
    ref={r["id"]:r for r in official["cases"]}
    dest=root/"reader/transfer";assets=dest/"frames";assets.mkdir(parents=True,exist_ok=True)
    cases=[]
    for rid,pi in records["pi"].items():
        original=ref[rid]
        case=dict(id=rid,task=pi["task"],instruction=original["instruction"],mode=pi["mode"],choices={},goals={},films={})
        for motor in ("pi","act"):
            rec=records[motor][rid]
            case["choices"][motor]=rec["choices"];case["goals"][motor]=rec["goals"];case["films"][motor]={}
            for arm in ("carry","early_retry","late_retry"):
                if motor=="pi":
                    o=original["arms"][{"carry":"carry10","early_retry":"early_retry10","late_retry":"late_retry10"}[arm]]
                    film=dict(frames=o["frames"],image="../foundation-recovery/"+o["image"],goal=int(o["success"]),fork=o["decision"])
                else:
                    with np.load(root/"native/test/sealed"/(rid+"_"+arm+".npz")) as d:
                        times=d["frames"].tolist();f=assets/(rid+"_"+arm+".webp")
                        if not f.exists():
                            sheet=Image.new("RGB",(8*64,128*((len(times)+7)//8)))
                            for i,(front,wrist) in enumerate(zip(d["rgb"],d["wrist"])):
                                x=(i%8)*64;y=(i//8)*128
                                sheet.paste(Image.fromarray(front).resize((64,64)),(x,y))
                                sheet.paste(Image.fromarray(wrist).resize((64,64)),(x,y+64))
                            sheet.save(f,format="WEBP",lossless=True,method=1)
                        film=dict(frames=times,goal=int(d["success"]),fork=int(d["fork"]),image="frames/"+f.name)
                case["films"][motor][arm]=film
        cases.append(case)
    payload=dict(cases=cases,panels={k:v["panels"] for k,v in result.items()})
    (dest/"data.js").write_text("window.TRANSFER="+json.dumps(payload,ensure_ascii=False,separators=(",",":"))+";\n")
    shutil.copyfile(Path(__file__).with_name("view.html"),dest/"index.html")

if __name__=="__main__":main(Path(sys.argv[1]))
