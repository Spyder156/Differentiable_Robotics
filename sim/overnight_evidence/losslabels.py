"""Sample the true 20 Hz loss-after-hold state only after computing contact persistence on native ticks."""
import argparse,json,os,time
from pathlib import Path
import numpy as np

def labels(path,ticks,cache=None):
    if cache is not None and cache.exists():
        with np.load(cache) as f:
            assert np.array_equal(ticks,f["ticks"]);return f["lost"]
    with np.load(path) as f:
        t=f["ticks"];idx=np.searchsorted(t,ticks);assert np.array_equal(ticks,t[idx])
        grasp=f["truth_grasp"].astype(bool);z=f["truth_positions"][:,:,2]-f["truth_z0"]
        prev=np.r_[f["previous"][6],f["actions"][:,6]]
        elevated=grasp&(z>=.025);stable=np.zeros_like(elevated);stable[2:]=elevated[:-2]&elevated[1:-1]&elevated[2:]
        past=np.maximum.accumulate(stable,0);empty=(~grasp)&(prev[:,None]>0)
        lost=np.zeros_like(grasp);lost[2:]=past[2:]&empty[:-2]&empty[1:-1]&empty[2:];result=lost[idx]
    return result

def main():
    r=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"));rows=[json.loads(s) for s in (r/"manifest.jsonl").read_text().splitlines()]
    done=set()
    while len(done)<len(rows):
        for row in rows:
            uid=row["id"]
            if uid in done:continue
            raw=r/"data"/row["split"]/(uid+".npz");out=r/"loss_labels"/row["split"]/(uid+".npz")
            if not raw.exists():continue
            if not out.exists():
                with np.load(raw) as f:t=f["ticks"];t=t[t%2==0]
                res=labels(raw,t);out.parent.mkdir(exist_ok=True,parents=True);tmp=out.with_suffix(".part")
                with tmp.open("wb") as f:np.savez_compressed(f,ticks=t,lost=res)
                tmp.replace(out)
            done.add(uid)
        if len(done)<len(rows):time.sleep(8)
    (r/"loss_labels.complete").touch()
if __name__=="__main__":main()
