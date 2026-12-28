"""Prospective one-reference transfer with standard agent-facing observations only."""
import hashlib,json,sys,time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
from matcher import estimate,weight

R=Path("/tmp/continuity_reference");G=Path("/tmp/continuity_grip")
sys.path.insert(0,str(G/"code"))
from live import BASE,H,image,words,VisualStream,Sim,AnchorAssets,Actor,history,sha,write_json


def archive_policy_source(p):
    # Explicit allowlist: no source object xyz, native state or evaluation labels enter the actor.
    keys=("img","mask","q","action","grasp","release","lift","K","E")
    with np.load(p) as f:return {k:f[k] for k in keys}


def replay_command(ref,t,q,delta):
    a=ref["action"][t].copy()
    w=weight(t,ref);wn=weight(t+1,ref)
    wp=ref["q"][t,:3]+w*delta
    # The native action range maps to at most 0.05m/tick before OSC feedback.
    xyz=14*(wp-q[:3])+a[:3]+(wn-w)*delta/.05
    err=(Rot.from_rotvec(ref["q"][t,3:6])*Rot.from_rotvec(q[3:6]).inv()).as_rotvec()
    a[:3]=np.clip(xyz,-1,1);a[3:6]=np.clip(a[3:6]+2*err,-1,1)
    return a


@torch.inference_mode()
def trial(sim,asset,vis,proj,actor,goal,case,ini,mode,ref,flip,lock):
    tag=case["suite"]+"_"+str(case["task"])+"_"+str(ini)+"_"+mode
    obs=sim.fresh_reset(case["suite"],case["task"],ini)
    start=sim.fingerprint();cam=hashlib.sha256(obs["img"].tobytes()+obs["state"].tobytes()).hexdigest()
    assert asset._clean(obs["task"])==asset._clean(case["instruction"])
    # All modes evaluate this common observer once. Only "visual" applies its result.
    loc=estimate(ref,obs["img"],flip)
    delta=np.asarray(loc["delta"]) if mode=="visual" else np.zeros(3)
    h=deque(maxlen=H);prev=torch.zeros(1,7,device="cuda")
    rgb=[];frames=[];qs=[];actions=[];nom=[];calls=[]
    for t in range(int(obs["max_steps"])):
        im=obs["img"];qraw=obs["state"];q=torch.as_tensor(qraw,device="cuda")[None]
        z=vis(proj.from_raw(asset.vision_batch([im]))).half().float()[:,None]
        h.append(actor.observe(z,q[:,None],prev[:,None],goal)[:,0].float())
        if t%10==0:
            with torch.autocast("cuda",dtype=torch.bfloat16):seq,_,_=actor.plan(history(h))
            seq=seq.float();calls.append(t)
        base=actor.native(seq[:,t%10])[0].cpu().numpy();a=base
        if mode!="parent" and t<len(ref["q"]):
            a=ref["action"][t] if mode=="replay" else replay_command(ref,t,qraw,delta)
        if t%12==0:frames.append(t);rgb.append(im[::2,::2].copy())
        actions.append(a.copy());qs.append(qraw.copy());nom.append(base.copy())
        obs=sim.step(a);prev=torch.tensor(a[None],device="cuda")
        if obs["success"]:break
    frames.append(t+1);rgb.append(obs["img"][::2,::2].copy())
    # All ground truth is received after the final action and cannot influence the policy.
    sim._send({"cmd":"end_metrics"});m=sim._recv()
    fields=m["fields"];extra={k:a.astype(np.float32) if k in ("pad","pos","center","rise") else a.astype(bool) for k,a in fields.items()}
    out=R/"outbox"/(tag+".npz");tmp=out.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**extra,**case,mode=mode,init=ini,lock=lock,initial=start,camera=cam,steps=len(actions),goal=bool(obs["success"]),
          q=qs,applied=actions,nominal=nom,issued=calls,object_names=np.asarray(m["objects"]),terminals=m["terminals"],goal_clauses=json.dumps(m["goals"]),
          source_pixel=loc["source_pixel"],match_pixel=loc["current_pixel"],match_error=loc["distance"],scale=loc["scale"],estimated_delta=loc["delta"],applied_delta=delta,
          frames=frames,rgb=rgb)
    tmp.replace(out);write_json(R/"receipts"/(tag+".json"),dict(file=out.name,size=out.stat().st_size,sha256=sha(out)))
    print(tag,len(actions),int(obs["success"]),np.round(loc["delta"]*1000,1).tolist(),flush=True)


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    p=json.loads((R/"protocol.json").read_text());v=json.loads((R/"validation.json").read_text());assert v["n"]==18
    paths=[R/x for x in ("protocol.json","validation.json","code/native.py","code/matcher.py","code/capture.py","code/validate.py")]+sorted((R/"refs").glob("*.npz"))
    paths+=[G/"code/live.py",G/"code/server.py",G/"input/predictive_11.pt",BASE/"code/policy.py",BASE/"inputs/predictive.pt",BASE/"inputs/projections.npz",BASE/"inputs/text_clip.npz",Path("/tmp/continuity_acquisition/native_probe.py"),Path("/tmp/continuity_acquisition/sim_server.py")]
    h={str(x):sha(x) for x in paths};lp=R/"native_lock.json"
    if lp.exists():assert json.loads(lp.read_text())==h
    else:write_json(lp,h)
    lock=sha(lp);actor=Actor().cuda().eval();actor.load_state_dict(torch.load(G/"input/predictive_11.pt",weights_only=True))
    asset=AnchorAssets();vis=image();proj=VisualStream(None,BASE/"inputs/projections.npz","cuda");txt=words()
    sim=Sim(port=22518,server=str(G/"code/server.py"),log=str(R/"logs/sim.log"))
    try:
        for c in p["cases"]:
            goal=txt[asset.task_id(c["instruction"])][None];ref=archive_policy_source(R/"refs"/(c["suite"]+"_"+str(c["task"])+".npz"))
            for ini in p["test_inits"]:
                for mode in p["variants"]:
                    tag=c["suite"]+"_"+str(c["task"])+"_"+str(ini)+"_"+mode
                    if not (R/"receipts"/(tag+".json")).exists():trial(sim,asset,vis,proj,actor,goal,c,ini,mode,ref,v["flip"],lock)
    finally:sim.close()
    (R/"COMPLETE").write_text(str(time.time()))


if __name__=="__main__":main()
