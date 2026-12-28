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
if __name__=="__main__":main()
