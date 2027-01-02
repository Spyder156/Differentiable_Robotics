"""Check actual physics, stereo pixels, and open-loop replay across independent environments."""
import json
import os
import sys

import numpy as np
from paired_env import ROOT,signature,start,terminal,write


if __name__=="__main__":
    records=[]
    stored=ROOT/"native/sanity/positive.npz"
    with np.load(stored,allow_pickle=False) as d:actions=d["actions"]
    for repeat in range(2):
        env=start(33213)
        images=[]
        try:
            env.fresh_reset("spatial",0,21)
            for suite,task,layout in (("spatial",0,16),("object",4,3),("goal",8,13),("10",0,23),("spatial",0,21)):
                obs=env.fresh_reset(suite,task,layout)
                initial=signature(env,obs)
                rec=dict(key=[suite,task,layout],initial=initial,scene=obs["scene"])
                images.append(np.stack((obs["img"],obs["wrist"])))
                if (suite,task,layout)==("spatial",0,21):
                    for n,a in enumerate(actions,1):
                        obs=env.step(a)
                        if obs["done"]:break
                    goal=terminal(env,obs)
                    rec.update(applied=n,success=goal["goal"],final=signature(env,obs))
                records.append(rec)
        finally:
            env.close()
        np.savez_compressed(ROOT/f"native/sanity/paired_pixels_{repeat}.npz",rgb=images)
        write(ROOT/"native/sanity/paired_diagnostic.json",dict(records=records,completed_engines=repeat+1))
    first,second=records[:5],records[5:]
    p0=np.load(ROOT/"native/sanity/paired_pixels_0.npz")["rgb"]
    p1=np.load(ROOT/"native/sanity/paired_pixels_1.npz")["rgb"]
    report=dict(records=records,matching_records=[a["initial"]==b["initial"] and a["scene"]["physics"]==b["scene"]["physics"] and a["scene"]["mjcf"]==b["scene"]["mjcf"] for a,b in zip(first,second)],
                pixel_max=np.abs(p0.astype(np.int16)-p1.astype(np.int16)).max((2,3,4)).tolist(),
                differing_pixels=np.any(p0!=p1,axis=-1).sum((2,3)).tolist())
    write(ROOT/"native/sanity/paired_diagnostic.json",report)
    assert all(report["matching_records"]) and all(r["success"] and r["applied"]==len(actions) for r in (first[-1],second[-1])),report
