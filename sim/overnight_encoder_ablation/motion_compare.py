"""Pair the chronology ablation by exact video frames and bootstrap whole tasks."""
import json
import sys
from pathlib import Path
import numpy as np


def compare(root):
    folder=root/"motion_readout"
    data=json.loads((folder/"scores.json").read_text());design=json.loads((root/"inputs/design.json").read_text())["splits"]
    rng=np.random.default_rng(11071)
    output={}
    for h in (1,4):
        with np.load(folder/f"ordered_{h}_predictions.npz") as ordered, np.load(folder/f"static_{h}_predictions.npz") as static:
            for split in ("validation","unseen"):
                ep,frame,y=(ordered[split+"_"+k] for k in ("ep","frame","true"))
                for k in ("ep","frame","true","prev"):
                    assert np.array_equal(ordered[split+"_"+k],static[split+"_"+k])
                mapping={r["id"]:r["task"] for r in design[split]}
                task=np.array([mapping[i] for i in ep]);assert set(mapping)==set(ep.tolist())
                p1,p2=(r[split+"_pred"] for r in (ordered,static))
                rec={}
                for field,fn in (("hand",lambda a:np.linalg.norm(a[:,:3],axis=1)),("aperture",lambda a:np.abs(a[:,3]))):
                    e1,e2=fn(p1-y),fn(p2-y);d=e1-e2
                    cue="hand_fast_source_cut_mm" if field=="hand" else "jaw_fast_source_cut_mm"
                    cut=data["arms"]["ordered"][str(h)][cue];assert cut==data["arms"]["static"][str(h)][cue]
                    for name,mask in (("all",np.ones(len(ep),bool)),("fast",fn(y)>cut)):
                        which=np.unique(task[mask])
                        means=np.array([d[mask&(task==t)].mean() for t in which])
                        draws=rng.choice(means,(10000,len(means))).mean(1)
                        rec[field+"_"+name]=dict(frames=int(mask.sum()),tasks=len(which),ordered_mm=float(e1[mask].mean()),
                            static_mm=float(e2[mask].mean()),task_mean_ordered_minus_static_mm=float(means.mean()),
                            task_interval_mm=np.quantile(draws,[.025,.975]).tolist(),
                            per_task_delta_mm={int(t):float(m) for t,m in zip(which,means)})
                output[f"{split}_{h}"]=rec
    dst=folder/"paired_scores.json";tmp=dst.with_suffix(".part");tmp.write_text(json.dumps(output,indent=2,allow_nan=False));tmp.replace(dst)


if __name__=="__main__":compare(Path(sys.argv[1]))
