"""Export an offline, synchronized two-camera comparison from the new corrected motor's futures."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from actuator_study import HERE
from drive import json_file
from prepare import digest


def picture(front,wrist):
    line=np.full((len(front),2,3),245,np.uint8);m=np.concatenate((front,line,wrist),axis=1)
    out=io.BytesIO();Image.fromarray(m).save(out,"JPEG",quality=79,subsampling=0)
    return "data:image/jpeg;base64,"+base64.b64encode(out.getvalue()).decode()


def render():
    report=json.loads((HERE/"results.json").read_text());cases=report["cases"]
    selection=[(cases[0],"First registered test case")]
    predicates=[
        ("First case with different early- and late-query goals",lambda r:r["per"]["always_early"]["success"]!=r["per"]["always_late"]["success"]),
        ("First case with different learned signed and direct outcomes",lambda r:r["per"]["signed"]["success"]!=r["per"]["direct"]["success"]),
        ("First case changed by querying the corrected motor",lambda r:len({r["per"][k]["success"]for k in ("fixed","always_early","always_late")})>1)]
    for caption,predicate in predicates:
        entry=next((r for r in cases if predicate(r)),None)
        if entry and all(c["id"]!=entry["id"]for c,_ in selection):selection.append((entry,caption))
    bundle=[]
    for case,why in selection:
        uid=case["id"];series={}
        for arm in ("fixed","always_early","always_late"):
            with np.load(HERE/"test/sealed"/(uid+"_"+arm+".npz"))as d:
                series[arm]=dict(ticks=d["frames"].tolist(),imgs=[picture(f,w)for f,w in zip(d["rgb"],d["wrist"])],
                    q=np.round(d["q"][:,:3]*1000,1).tolist(),grip=np.round(d["a"][:,6],3).tolist(),
                    launches=d["launch"].tolist(),fork=int(d["fork"]),steps=int(d["steps"]),success=bool(d["success"]),
                    initial=str(d["initial"]),instruction=str(d["instruction"]))
        assert len({r["initial"]for r in series.values()})==1
        bundle.append(dict(id=uid,selection=why,series=series,signed=case["per"]["signed"]["choice"],
                           direct=case["per"]["direct"]["choice"]))
    comparison=report["statistics"]["all"]
    data=json.dumps(dict(examples=bundle,summary={k:comparison[k]for k in ("fixed","signed","direct","transfer_signed","transfer_direct","hindsight")}),separators=(",",":"))
    template=(Path(__file__).with_name("actuator_view.html")).read_text()
    target=HERE/"viewer.html";target.write_text(template.replace("/*STUDY_DATA*/{}",data))
    json_file(HERE/"viewer_receipt.json",dict(sha256=digest(target),results=digest(HERE/"results.json"),
                  examples=[dict(id=b["id"],selection=b["selection"])for b in bundle],all_real_images=True))


if __name__=="__main__":render()
