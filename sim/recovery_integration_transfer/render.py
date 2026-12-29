"""Re-render the released motor's exact observed inputs at its two opportunities."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from environment import fresh, pack, digest

def render(row,path,output):
    with np.load(path) as f:
        a=f["a"];q=f["q"];times=np.array([int(f["early"]),int(f["late"])])
        front=f["front"];q_hash=f["qs"];physics=f["physical"]
        launch=f["launch"];plans=f["plans"]
    valid=times[(times>=0)&(times<len(a))]
    wanted=sorted({k for t in valid for k in range(max(0,int(t)-19),int(t)+1)})
    env,phy,obs,instruction=fresh(row);frames=[]
    try:
        targets=set(wanted)
        for tick in range(max(wanted,default=-1)+1):
            if tick in targets:
                im,_,robot=pack(obs)
                assert digest(im)==front[tick] and digest(robot)==q_hash[tick] and np.array_equal(robot,q[tick]),(row["id"],tick,"image/state")
                assert digest(env.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl)==physics[tick],(row["id"],tick,"physics")
                frames.append(im)
            if tick<max(wanted):
                phy.force(row,tick,row["phases"]);obs,_,_,_=env.step(a[tick].astype(float).tolist())
    finally:
        env.close()
    final=output/(row["id"]+".npz");partial=final.with_suffix(".part")
    with partial.open("wb") as file:
        np.savez_compressed(file,id=row["id"],language=instruction,frames=frames,visible=wanted,
            q=q[:-1],prev=np.vstack([np.zeros((1,7),"f"),a])[:-1],launch=launch,plans=plans,times=times,
            observed_pixels=front[wanted],observed_physics=physics[wanted])
    partial.replace(final)

def main(base,split,lane,width):
    work=base/("foundation_source" if split=="source" else "foundation")
    os.environ["RECOVERY_INTEGRATION"]=str(work)
    spec=json.loads((work/"protocol.json").read_text())
    out=base/"transfer"/split;out.mkdir(exist_ok=True,parents=True)
    for r in spec["cases"][lane::width]:
        if (out/(r["id"]+".npz")).exists():continue
        path=work/"results"/(r["id"]+"_carry10.npz")
        while not path.exists():time.sleep(3)
        render(r,path,out)
    (out/f"lane_{lane}.complete").touch()

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
