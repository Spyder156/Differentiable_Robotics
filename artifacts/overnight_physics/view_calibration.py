"""Publish the actual synchronized calibration photographs and their fractional-RGB changes."""
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def sprite(frames):
    tile = frames.shape[1]
    sheet = Image.new("RGB", (8*tile, ((len(frames)+7)//8)*tile))
    for i, image in enumerate(frames):
        sheet.paste(Image.fromarray(image), (i%8*tile, i//8*tile))
    stream = io.BytesIO()
    sheet.save(stream,format="WEBP",lossless=True,method=3)
    return "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def export(root):
    folder=root/"encoder_ablation/substep/second_view"
    assert (folder/"verified.sha256").exists()
    score=json.loads((folder/"scores.json").read_text())
    config=json.loads((folder/"protocol.json").read_text())
    tasks=json.loads((folder.parent/"protocol.json").read_text())["cases"]
    descriptions={r["id"]:r["instruction"] for r in tasks}
    out={}
    for name in config["cases"]:
        case={"instruction":descriptions[name],"views":{},"metrics":{}}
        with np.load(folder/(name+".npz")) as data:
            case["object"]=data["object_name"].item()
            case["offsets"]=(1000*data["offsets"]).round(4).tolist()
            case["states"]=data["state_sha"].tolist()
            for src in ("front","wrist"):
                imgs=data[src]
                magnitude=np.abs(imgs-imgs[0]).max(-1)
                # One common linear intensity scale for every scene, view, direction and radius.
                gain=np.clip(magnitude/8,0,1)
                rgb=np.stack([gain*255,gain*170,gain*68],axis=-1).round().astype("uint8")
                case["views"][src]=dict(rgb=sprite(np.clip(imgs,0,255).round().astype("uint8")),delta=sprite(rgb),
                    changed=(magnitude>.25).sum((1,2)).astype(int).tolist())
        for arm in ("dino","ordered","static"):
            case["metrics"][arm]=score["per_task"][arm][name]
        out[name]=case
    template=Path(__file__).with_suffix(".html").read_text()
    html=template.replace("__STUDY__",json.dumps(out,separators=(",",":"),allow_nan=False).replace("</","<\\/"))
    path=root/"reader/two-camera-calibration.html"
    tmp=path.with_suffix(".part");tmp.write_text(html);tmp.replace(path)
    print(len(out),sum(len(r["states"]) for r in out.values()),path.stat().st_size)


if __name__=="__main__":export(Path(sys.argv[1]))
