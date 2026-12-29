"""A dedicated native LIBERO child. All hidden state is exclusively recorded as audit data."""
import os
import random
import sys
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np
from PIL import Image

BASE=Path(os.environ["RECOVERY_INTEGRATION"])
sys.path.insert(0,str(BASE/"reference/code"))
from collect import BENCH,CACHE,SUITES,Physical,OffScreenRenderEnv,get_libero_path,shift,pack,digest
from recovery_native import Recovery

def fresh(row):
    meta=row["meta"];suite=SUITES[meta["suite"]]
    if suite not in CACHE:CACHE[suite]=BENCH[suite]()
    group=CACHE[suite];spec=group.get_task(meta["task"])
    random.seed(0);np.random.seed(0)
    env=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"),spec.problem_folder,spec.bddl_file),
                           camera_heights=256,camera_widths=256)
    env.seed(0);env.reset();env.set_init_state(group.get_task_init_states(meta["task"])[row["init"]])
    phy=Physical(env,meta["object"]);obs=phy.settle(shift(row))
    return env,phy,obs,spec.language

def packet(env,phy,obs,t):
    img,wrist,q=pack(obs);p,ct,g,c=phy.read(t)
    state=digest(env.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl)
    return dict(img=img,wrist=wrist,q=q,physics=state,grasp=g,rise=(p[:,2]-phy.z0).astype("f"),
                touch=ct,clauses=c)

def serve(sock):
    listener=Listener(sock,family="AF_UNIX");conn=listener.accept();env=None
    try:
        while True:
            msg=conn.recv();cmd=msg["cmd"]
            if cmd=="quit":break
            if cmd=="reset":
                if env is not None:env.close()
                row=msg["row"];env,phy,obs,lang=fresh(row);tick=0
                with np.load(BASE/"reference/recovery/refs"/(row["task_name"]+".npz")) as f:
                    recovery=Recovery({k:f[k]for k in f.files})
                data=packet(env,phy,obs,tick)
                data.update(instruction=lang,names=phy.names,target=phy.index,done=False,
                            initial=digest(env.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl,data["img"],data["wrist"],data["q"]))
            else:
                if cmd=="retry":
                    img,_,q=pack(obs)
                    im=np.asarray(Image.fromarray(img).resize((128,128),Image.Resampling.BICUBIC))
                    action=recovery.action(msg["age"],im,q)
                else:action=np.asarray(msg["a"],dtype=np.float32)
                phy.force(row,tick,row["phases"]);obs,_,done,_=env.step(action.astype(float).tolist());tick+=1
                data=packet(env,phy,obs,tick);data.update(done=done,applied=action)
            conn.send(data)
    finally:
        if env is not None:env.close()
        listener.close()

if __name__=="__main__":serve(sys.argv[1])
