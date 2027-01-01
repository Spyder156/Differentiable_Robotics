"""Write synchronized, explicitly outcome-selected illustrations of verified native timing trials."""
import argparse
import json
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb


COLORS=[(33,110,141),(231,131,57),(75,154,107),(164,92,159)]


def export(root,out,case,paths):
    tapes=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            tapes.append({k:data[k] for k in ("frames","frame_ticks","observed","a","launch","goal","instruction","score","age","initial")})
    assert str(tapes[0]["initial"])==str(tapes[1]["initial"])
    states=np.concatenate([t["observed"] for t in tapes])
    center=states.mean(0)
    _,s,vt=np.linalg.svd(states-center,full_matrices=False)
    views=[]
    for label,t in zip(("Fixed","Geometry"),tapes):
        result="solved" if t["goal"] else "failed"
        views.extend([rrb.Spatial2DView(origin=f"{label}/images",name=f"{label} · {result} · exterior and wrist"),
                      rrb.Spatial3DView(origin=f"{label}/space",name=f"{label} · chunk-colored mixed state"),
                      rrb.TimeSeriesView(origin=f"{label}/signals",name=f"{label} · PC4, age, opening and jaw")])
    rr.init(f"LIBERO · {case}");rr.save(out,default_blueprint=rrb.Blueprint(rrb.Grid(*views,grid_columns=3),collapse_panels=True))
    rr.log("instruction",rr.TextDocument(str(tapes[0]["instruction"])),static=True)
    for label,t in zip(("Fixed","Geometry"),tapes):
        projected=(t["observed"]-center)@vt[:4].T
        starts=np.asarray(t["launch"],int);T=len(projected)
        segments=[projected[a:b,:3] for a,b in zip(starts,[*starts[1:],T]) if b>a]
        rr.log(f"{label}/space/path",rr.LineStrips3D(segments,colors=[COLORS[i%len(COLORS)] for i in range(len(segments))]),static=True)
        rr.log(f"{label}/space/openings",rr.Points3D(projected[starts,:3],colors=[(60,60,60)],radii=.035),static=True)
        frames=dict(zip(t["frame_ticks"],t["frames"]))
        for tick in range(T+1):
            rr.set_time("control",sequence=tick)
            if tick in frames:
                photo=np.ascontiguousarray(np.concatenate(frames[tick],axis=1))
                rr.log(f"{label}/images/stereo",rr.Image(photo).compress(jpeg_quality=95))
            if tick==T:
                break
            age=int(t["age"][tick])
            rr.log(f"{label}/space/current",rr.Points3D(projected[tick:tick+1,:3],colors=[(217,49,54)],radii=.075))
            for channel,val in (("pc4",projected[tick,3]),("age",age),("opening",tick in starts),("jaw",t["a"][tick,6])):
                rr.log(f"{label}/signals/{channel}",rr.Scalars(float(val)))
    rr.disconnect()
    return dict(case=case,instruction=str(tapes[0]["instruction"]),fixed=bool(tapes[0]["goal"]),geometry=bool(tapes[1]["goal"]),
                source=[str(p.relative_to(root)) for p in paths],file=out.name,variance_fraction=(s[:4]**2/s.dot(s)).tolist())


def main(root):
    out=root/"reruns";out.mkdir(exist_ok=True)
    rows=[]
    for panel,(fixed,geo,long) in {"geometry_gain":(False,True,False),"geometry_loss":(True,False,False),"both_solve":(True,True,False),"both_fail_long":(False,False,True)}.items():
        for seed in (11,22,33):
            dirs=[root/"native/trials"/f"command_{seed}_5400_{schedule}" for schedule in ("fixed","geometry")]
            for path in sorted(dirs[0].glob("*.npz")):
                pair=[path,dirs[1]/path.name]
                if path.stem.startswith("10_")!=long:continue
                with np.load(pair[0]) as a,np.load(pair[1]) as b:
                    match=(bool(a["goal"]),bool(b["goal"]))==(fixed,geo)
                if match:
                    rows.append(export(root,out/f"{panel}.rrd",path.stem,pair))
                    break
            else:continue
            break
    if len(rows)!=4:raise RuntimeError("Missing requested physical outcome stratum")
    (out/"selection.json").write_text(json.dumps(dict(selection="First matching archived case in seed and case order for each listed outcome. The PCA basis is shared within each pair and used only for visualization. Cameras are saved every fifth control. The aggregate counts include every enrolled start.",examples=rows),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);main(p.parse_args().root)
