"""Pack a matched film of every long instruction, with and without its demonstrations."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def film(file):
    with np.load(file) as d:
        rgb=d["rgb"]; side=rgb.shape[1]; frames=d["frames"]; n=int(d["steps"])
        assert len(frames)==len(rgb) and frames[0]==0 and frames[-1]==n
        sheet=Image.new("RGB",(8*side,((len(rgb)+7)//8)*side))
        for t,im in enumerate(rgb):sheet.paste(Image.fromarray(im),((t%8)*side,(t//8)*side))
        content=io.BytesIO();sheet.save(content,"WEBP",quality=88,method=4)
        z=dict(camera="data:image/webp;base64,"+base64.b64encode(content.getvalue()).decode(),side=side,
               ticks=frames.tolist(),launch=d["launch"].tolist(),steps=n,success=bool(d["success"]),
               jaw=(1000*np.abs(d["q"][:,6]-d["q"][:,7])).round(2).tolist(),
               command=d["a"][:,6].astype(int).tolist(),clauses=d["clauses"].sum(1).astype(int).tolist(),
               goal_count=d["clauses"].shape[1],target=d["objects"][d["terminals"]].tolist(),
               held=(d["grasp"][:,d["terminals"]] & (d["rise"][:,d["terminals"]]>=.025)).astype(int).tolist(),
               start=d["start"].tolist(),instruction=d["task_name"].item(),task_index=d["task_index"].item(),
               file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        z["direction_score"]={}
        if "turn" in d.files and len(d["turn"])==len(d["boundary_ticks"]):
            z["direction_score"]={int(t):round(float(v),3) for t,v in zip(d["boundary_ticks"],d["turn"]) if np.isfinite(v)}
    return z


def publish(root):
    r=root/"long_geometry"; assert (r/"verified.json").exists()
    ids={k:set(json.loads((r/k/"strong_protocol.json").read_text())["exposed_task_ids"]) for k in ("even","odd")}
    items={}
    for i in range(10):
        case=f"10_t{i:02d}_i05.npz"
        path=lambda fold,rule:r/fold/"strong_native"/rule/case
        with np.load(path("even","turn_11_turn")) as f:idx=int(f["task_index"])
        exposed,held=sorted(ids,key=lambda k:idx not in ids[k]); assert idx in ids[exposed] and idx not in ids[held]
        order=[("exposed_turn",exposed,"turn_11_turn"),("withheld_turn",held,"turn_11_turn"),("exposed_fixed",exposed,"fixed_11_fixed"),
            ("exposed_direct",exposed,"direct_11_direct"),("exposed_draw",exposed,"turn_11_duration_draw"),("exposed_stock",exposed,"stock_11_stock")]
        variants={name:film(path(fold,rule)) for name,fold,rule in order}
        assert len({tuple(v["start"]) for v in variants.values()})==1
        items[str(i)]=variants
    template=Path(__file__).with_suffix(".html").read_text()
    text=template.replace("__FILMS__",json.dumps(items,separators=(",",":"),allow_nan=False).replace("</","<\\/"))
    dest=root/"reader/long-instructions.html";tmp=dest.with_suffix(".part");tmp.write_text(text);tmp.replace(dest)
    print(len(items),sum(map(len,items.values())),dest.stat().st_size)


if __name__=="__main__":publish(Path(sys.argv[1]))
