"""Compare the real still-committed carry commands with successful recovery at the fork."""
import json

import numpy as np

from drive import LOCAL,NATIVE,json_file
from prepare import digest


def audit():
    manifest=json.loads((LOCAL/"source_manifest.json").read_text());samples=[]
    for row in manifest["selected"]:
        uid=row["id"];t=row["start"]
        with np.load(NATIVE/"source/branches"/(uid+"_carry.npz"))as carry,np.load(NATIVE/"source/branches"/row["filename"])as retry:
            assert int(retry["fork"])==t and str(carry["initial"])==str(retry["initial"])
            assert np.array_equal(carry["q_hash"][:t+1],retry["q_hash"][:t+1]) and np.array_equal(carry["front_hash"][:t+1],retry["front_hash"][:t+1])
            launches=carry["launch"];j=int(np.searchsorted(launches,t,"left")-1);age=t-int(launches[j]);assert age==5
            length=min(5,len(carry["a"])-t,len(retry["a"])-t)
            queued=carry["proposal"][j,age:age+length];real=carry["a"][t:t+length];correct=retry["a"][t:t+length]
            assert np.array_equal(queued,real)
            samples.append(dict(id=uid,arm=row["arm"],fork=t,n=length,
                opposite=((real[:,6]>0)!=(correct[:,6]>0)).tolist(),translation=np.abs(real[:,:3]-correct[:,:3]).mean(1).tolist()))
    measures={}
    for n in (1,5):
        valid=[(r["opposite"][:n],r["translation"][:n])for r in samples]
        measures[n]=dict(eligible_forks=len(valid),valid_commands=sum(len(x)for x,_ in valid),
                  opposite_gripper_commands=sum(sum(x)for x,_ in valid),any_opposite_forks=sum(any(x)for x,_ in valid),
                  mean_absolute_translation_per_axis=float(np.mean([e for _,y in valid for e in y])))
    json_file(LOCAL/"source_queued_disagreement.json",dict(source_manifest=digest(LOCAL/"source_manifest.json"),
              enrolled_successful_forks=len(samples),source_cases=len({r["id"]for r in samples}),measures=measures,rows=samples))


if __name__=="__main__":audit()
