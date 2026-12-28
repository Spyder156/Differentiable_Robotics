"""Measure full DINO displacement and image divergence against native matched trajectories."""
import collections,json
import numpy as np
from bank import R
from train import savejson

def distribution(v):
    a=np.asarray([x for x in v if x is not None and np.isfinite(x)],float)
    return dict(n=len(a),p10_p50_p90=np.quantile(a,[.1,.5,.9]).tolist() if len(a) else None)

def main():
    rows=[json.loads(v) for v in (R/"manifest.jsonl").read_text().splitlines()]
    loc={v["id"]:v for v in rows}
    docs=json.loads((R/"physics_inventory.json").read_text())
    strides=[]
    for m in rows:
        if m["mode"]!="nominal" or m["split"]!="train":continue
        with np.load(R/"features/train"/(m["id"]+".npz")) as f:strides.append(f["full_dino_step"])
    scale=np.median(np.concatenate(strides),axis=0)
    measures=[]
    for p in docs["pairs"]:
        if p["mode"] not in ("slick","slip") or p["split"] not in ("newlayout","newtask"):continue
        fpath=R/"features"/p["split"]/(p["id"]+".npz")
        with np.load(fpath) as f:
            tick=f["ticks"];dd=f["full_dino_nominal_distance"];event=int(f["ref_close"])-1 if p["mode"]=="slick" else int(f["ref_grasp"])+3
            onset=[];pix=[]
            for j,k in enumerate(("rgb","wrist")):
                large=dd[:,j]>scale[j];where=np.flatnonzero(large[:-1]&large[1:]&(tick[:-1]>event))
                onset.append(int(tick[where[0]]-event)*50 if len(where) else None)
                t=p[k+"_first_divergence"];pix.append((t-event)*50 if t is not None else None)
            pre=(tick<=event)&np.isfinite(dd).all(1)
            i=np.flatnonzero(tick<=int(f["decision"]))[-1]
            measures.append(dict(id=p["id"],group=p["group"],split=p["split"],mode=p["mode"],opposite=p["opposite"],
                            first_pixel_ms=pix,first_typical_DINO_step_ms=onset,
                            peak_prefork=float(np.max(dd[pre])) if pre.any() else None,at_decision_in_typical_steps=[float(x) if np.isfinite(x) else None for x in dd[i]/scale]))
    sums={}
    for sp in ("newlayout","newtask"):
        for m in ("slick","slip","both"):
            for inclusion in ("all","opposite","same_outcome"):
                sub=[r for r in measures if r["split"]==sp and (m=="both" or r["mode"]==m) and (inclusion=="all" or r["opposite"]==(inclusion=="opposite"))]
                agg={}
                for j,k in enumerate(("exterior","wrist")):
                    agg[k]={what:distribution([r[what][j] for r in sub]) for what in ("first_pixel_ms","first_typical_DINO_step_ms","at_decision_in_typical_steps")}
                sums[sp+"/"+m+"/"+inclusion]=dict(n=len(sub),views=agg,nonzero_preforks=sum((r["peak_prefork"] or 0)>0 for r in sub))
    savejson(R/"visible_changes.json",dict(raw_coordinates_per_view=13056,source_median_adjacent_step=scale.tolist(),summary=sums,measurements=measures))

if __name__=="__main__":main()
