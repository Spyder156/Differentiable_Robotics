"""Pair recognition after conditioning on realized maximum motion since the physical intervention."""
import json

import numpy as np
from gentle_physics import G,put,stats
from gentle_report import score_pairs


def main():
    rows=json.loads((G/"physics_inventory.json").read_text())["episodes"]
    scores=json.loads((G/"frozen_observers.json").read_text())["outputs"];out={}
    for name,mode,time in (("acquisition","grip_selected","decision"),("retention","retention_selected","retention")):
        for measure in ("xy","xyz"):
            key=f"max_{measure}_to_{time}_mm"
            for lim in (25,50):
                ids={x["group"] for x in rows if x["mode"]==mode and x[key] is not None and x[key]<=lim}
                selected=[x for x in rows if x["group"] in ids];task={}
                for split in ("all","newlayout","newtask"):
                    v=score_pairs(selected,scores,mode,split,name)
                    task[split]={k:v[k] for k in ("counts","ranks")}
                out[f"{name}_{measure}_under{lim}mm"]=task
    put(G/"small_displacement.json",dict(unit="Matched target-phase groups. Sensitivity conditions on true maximum XY/XYZ departure of the named object from its own nominal trajectory up to the corresponding landmark, in millimetres. These are hidden evaluator-only filters. Report both unchanged and informative pairs. Threshold of 25mm was specified in calibration protocol; 50mm shown descriptively.",results=out))
def annotate():
    path=G/"index.html"
    if not path.is_file():return
    page=path.read_text()
    if 'id="small-motion"' in page:return
    data=json.loads((G/"small_displacement.json").read_text())["results"]
    xyz=data["acquisition_xyz_under25mm"]["all"];xy=data["acquisition_xy_under25mm"]["all"]
    count=lambda r,k:round(sum(x["correct"] for x in r["ranks"][k]["by_task"].values()))
    n=xyz["counts"];m=n.get("hurts",0)+n.get("helps",0);k=xy["counts"];h=k.get("hurts",0)+k.get("helps",0)
    copy=(f'<section id="small-motion"><h2>What happens when the object barely moves?</h2><p>In {n["all_matched"]} pairs the target stayed within 25 mm of its nominal trajectory in all three dimensions. Only {m} changed acquisition outcome. The causal observer and latest-frame observer each ordered {count(xyz,"causal_all")}/{m} correctly, the observed-prefix observer {count(xyz,"prefix_all")}/{m}, and the vision-only observer {count(xyz,"prefix_vision")}/{m}. Counting only horizontal displacement leaves {h} changes among {k["all_matched"]} pairs. The causal observer ordered {count(xy,"causal_all")}/{h} correctly. These few reversals leave recognition of very small 3D grasp changes unresolved. <a href="small_displacement.json">Every physically filtered result</a></p></section>')
    marker='<h2>Frozen sensor readouts</h2>';assert marker in page
    tmp=path.with_suffix(".revision");tmp.write_text(page.replace(marker,copy+marker));tmp.replace(path)

if __name__=="__main__":
    main();annotate()
