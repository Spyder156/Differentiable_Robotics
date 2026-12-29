"""Actual native rollouts of the public foundation policy and the shared recovery motor."""
import hashlib
import json
import os
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from PIL import Image

from environment import fresh, pack, digest, Recovery

BASE=Path(os.environ["RECOVERY_INTEGRATION"])
HORIZON={"10":520,"spatial":220,"object":280,"goal":300}

def small(img,size):
    return np.asarray(Image.fromarray(img).resize((size,size),Image.Resampling.BICUBIC))

def seed(row,t):
    # Matched sibling perturbations receive identical noise streams at the same query time.
    v=f"recovery-public-policy/{row['task_name']}/{row['init']}/{t}"
    return int.from_bytes(hashlib.sha256(v.encode()).digest()[:8],"little")

def episode(row,arm,conn,base,path):
    env,phy,obs,instruction=fresh(row)
    try:
        rgb,wrist,q=pack(obs)
        initial=digest(env.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl,rgb,wrist,q)
        initial_parts=[digest(env.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl),digest(rgb),digest(wrist),digest(q)]
        with np.load(BASE/"reference/recovery/refs"/(row["task_name"]+".npz")) as f:
            recovery=Recovery(dict(f))
        suite=row["meta"]["suite"]
        horizon=HORIZON[suite]
        ph=row["phases"]
        deadline=max(15,5+10*int(np.floor((ph["close"]-6-5)/10+.5)))
        lag=max(10,10*int(np.floor((ph["decision"]-(ph["close"]-6))/10+.5)))
        interval=5 if arm=="carry5" else 10
        early,late=None,None
        go=None
        if base is not None:
            early,late=(int(base[k]) for k in ("early","late"))
            if arm in ("early_retry10","late_retry10"):
                go=early if arm=="early_retry10" else late
                if go<0:go=None
        ticks,films,wfilms,states,actions,starts,plans=[],[],[],[],[],[],[]
        hashes,physical,front,wrs,qs,held,rise=[],[],[],[],[],[],[]
        prev=np.zeros(7,"f");plan=None;done=False;fork=-1
        for t in range(horizon+1):
            rgb,wrist,q=pack(obs)
            cur=[digest(env.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl),digest(rgb),digest(wrist),digest(q)]
            physical.append(cur[0]);front.append(cur[1]);wrs.append(cur[2]);qs.append(cur[3]);hashes.append(digest(*[np.array(v) for v in cur]))
            if base is not None and arm!="carry5" and (go is None or t<=go):
                assert cur[0]==base["physical"][t] and cur[3]==base["qs"][t],(row["id"],arm,t)
            states.append(q)
            xyz,_,grasp,_=phy.read(t);held.append(bool(grasp[phy.index]));rise.append(xyz[phy.index,2]-phy.z0[phy.index])
            if t%8==0 or t==horizon or done:
                ticks.append(t);films.append(small(rgb,64));wfilms.append(small(wrist,64))
            if done or t==horizon:break
            if arm in ("early_retry10","late_retry10"):
                if go is None or t<go:
                    u=base["a"][t]
                    if t%10==0:
                        j=t//10;starts.append(t);plans.append(base["plans"][j])
                else:
                    if fork<0:fork=t
                    u=recovery.action(t-go,small(rgb,128),q)
            else:
                if t%interval==0:
                    conn.send(dict(img=rgb,wrist=wrist,state=q,task=instruction,seed=seed(row,t)))
                    plan=conn.recv()
                    assert plan.shape==(10,7) and np.isfinite(plan).all()
                    starts.append(t);plans.append(plan)
                    if t==0 and base is not None:
                        assert np.array_equal(plan,base["plans"][0]),(row["id"],"first proposal")
                age=t%interval
                if arm=="carry10" and early is None and t>=15 and age==5:
                    if (prev[6]<0 and (plan[age:10,6]>0).any()) or t>=deadline:
                        early=t;late=t+lag
                u=plan[age]
            phy.force(row,t,ph)
            obs,_,done,_=env.step(np.asarray(u,float).tolist());prev=u
            actions.append(u.copy())
        result=dict(arm=arm,id=row["id"],task=row["task_name"],instruction=instruction,initial=initial,
            initial_parts=initial_parts,success=bool(done),steps=t,early=-1 if early is None else early,
            late=-1 if late is None else late,fork=fork,a=actions,q=states,launch=starts,plans=plans,
            physical=physical,front=front,wrist_hash=wrs,qs=qs,frames=ticks,rgb=films,wrist=wfilms,grasp=held,rise=rise)
        tmp=path.with_suffix(".part")
        with tmp.open("wb") as f:np.savez_compressed(f,**result)
        tmp.replace(path)
    finally:env.close()

def main():
    spec=json.loads((BASE/"protocol.json").read_text())
    output=BASE/"results";output.mkdir(exist_ok=True)
    with Client(os.environ["PI_RECOVERY_SOCKET"],family="AF_UNIX") as conn:
        for case in spec["cases"]:
            base=None
            for arm in spec["arms"]:
                path=output/(case["id"]+"_"+arm+".npz")
                if not path.exists():episode(case,arm,conn,base,path)
                if arm=="carry10":
                    with np.load(path) as f:base={k:f[k] for k in ("early","late","physical","qs","a","plans")}
            print(case["id"],"all four terminal futures stored",flush=True)
        conn.send(None)
    (BASE/"finished").touch()

if __name__=="__main__":main()
