"""Compare coherent source positions and orientations with a matched live ACT motor and directional sham."""
import os,sys,time,json,hashlib
from collections import deque
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
from pose_math import anchor,template_world,controller
G=Path("/tmp/continuity_grip");R=Path("/tmp/continuity_pose")
sys.path.insert(0,str(G/"code"))
from live import BASE,H,image,words,VisualStream,Sim,AnchorAssets,Actor,history,sha,write_json


def opportunity(dist,span):
    # Every comparator uses the very same baseline future on this case, a privileged diagnostic.
    stop=min(160,max(8,len(dist)-span))
    ix=np.arange(8,min(stop+1,len(dist)))
    if not len(ix):return 0
    hits=ix[dist[ix]<=.14]
    return int(hits[0] if len(hits) else ix[dist[ix].argmin()])


@torch.inference_mode()
def trial(sim,asset,vis,proj,actor,goal,case,mode,ref,lock):
    cid=f'{case["suite"]}_{case["task"]}_{case["init"]}';tag=cid+"_"+mode;tim=R/"routing"/(cid+"_timing.json");sham=R/"routing"/(cid+"_angular.npz")
    on=-1 if mode=="parent" else json.loads(tim.read_text())["onset"]
    ang=None
    if mode=="angular_sham":
        with np.load(sham) as f:ang=f["commands"]
    sign=1 if hashlib.sha256(cid.encode()).digest()[0]%2 else -1
    obs=sim.fresh_reset(case["suite"],case["task"],case["init"]);fingerprint=sim.fingerprint()
    camera=hashlib.sha256(obs["img"].tobytes()+obs["state"].tobytes()).hexdigest()
    assert asset._clean(obs["task"])==asset._clean(case["instruction"])
    h=deque(maxlen=H);prev=torch.zeros(1,7,device="cuda");qs=[];rgb=[];frames=[];applied=[];nom=[];targets=[];wrist=[];desired=[];errors=[];first_wp=[];calls=[]
    anch=None;T=int(obs["max_steps"]);span=24+len(ref["action"]);used=0
    for t in range(T):
        im=obs["img"];q=torch.as_tensor(obs["state"],device="cuda")[None]
        obj=np.asarray(obs["privileged_subject_pose"][case["target"]]);site=obs["controlled_wrist_site"]
        t0,_=template_world(obj,ref,0);first_wp.append(np.linalg.norm(t0-obs["state"][:3]))
        targets.append(obj.copy());wrist.append(Rot.from_matrix(site).as_rotvec())
        z=vis(proj.from_raw(asset.vision_batch([im]))).half().float()[:,None];h.append(actor.observe(z,q[:,None],prev[:,None],goal)[:,0].float())
        if t%10==0:
            with torch.autocast("cuda",dtype=torch.bfloat16):seq,_,_=actor.plan(history(h))
            seq=seq.float();calls.append(t)
        baseline=actor.native(seq[:,t%10])[0].cpu().numpy();act=baseline.copy();phase=t-on
        wp=np.full(3,np.nan);e=np.array([np.nan,np.nan])
        if mode!="parent" and 0<=phase<span:
            if phase==0:anch=obj.copy()
            idx=max(0,phase-24);used+=1;w=ang[min(phase,len(ang)-1)] if ang is not None else None
            act,wp,wt=controller(ref,anch,idx,obs["state"],site,phase,mode,baseline,sign,w)
            e=np.array([np.linalg.norm(wp-obs["state"][:3]),(wt*Rot.from_matrix(site).inv()).magnitude()])
        if mode=="position":assert np.array_equal(act[3:6],baseline[3:6])
        desired.append(wp);errors.append(e)
        if t%12==0:frames.append(t);rgb.append(im[::2,::2].copy())
        qs.append(obs["state"]);applied.append(act);nom.append(baseline)
        obs=sim.step(act);prev=torch.tensor(act[None],device="cuda")
        if obs["success"]:break
    frames.append(t+1);rgb.append(obs["img"][::2,::2].copy());applied=np.asarray(applied)
    sim._send({"cmd":"end_metrics"});m=sim._recv();extra={k:a.astype(np.float32) if k in ("pad","pos","center","rise") else a.astype(bool) for k,a in m["fields"].items()}
    if mode=="parent":write_json(tim,dict(onset=opportunity(np.asarray(first_wp),span),span=span))
    if mode=="pose":
        assert used>0
        np.savez(sham,commands=applied[on:on+used,3:6])
    out=R/"outbox"/(tag+".npz");tmp=out.with_suffix(".part")
    with tmp.open("wb") as f:np.savez_compressed(f,**extra,**case,mode=mode,lock=lock,initial=fingerprint,camera=camera,steps=len(applied),goal=bool(obs["success"]),
        q=np.array(qs),applied=applied,nominal=np.asarray(nom),issued=calls,object_pose=np.asarray(targets),wrist_rotation=np.asarray(wrist),desired_position=np.asarray(desired),
        pose_error=np.asarray(errors),onset=on,span=span,used=used,rotation_sign=sign,angular_reference_steps=0 if ang is None else len(ang),
        objects=np.asarray(m["objects"]),terminals=np.asarray(m["terminals"],int),receivers=np.asarray(m["receivers"],int),goal_clauses=json.dumps(m["goals"]),frames=frames,rgb=rgb)
    tmp.replace(out);write_json(R/"receipts"/(tag+".json"),dict(file=out.name,size=out.stat().st_size,sha256=sha(out)))
    print(tag,len(applied),int(obs["success"]),on,used,flush=True)


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    p=json.loads((R/"protocol.json").read_text());cal=json.loads((R/"calibration.json").read_text())
    assert cal["axes_positive"] and cal["all_grasp"] and cal["all_held_lift"]
    paths=[R/"protocol.json",R/"calibration.json",R/"code/native.py",R/"code/server.py",R/"code/pose_math.py",R/"code/calibrate.py",G/"code/live.py",G/"code/server.py",
        G/"input/predictive_11.pt",G/"input/new_language.npz",G/"input/new_words.json",BASE/"code/policy.py",BASE/"code/study.py",BASE/"inputs/predictive.pt",
        BASE/"inputs/projections.npz",BASE/"inputs/text_clip.npz",Path("/tmp/continuity_acquisition/native_probe.py"),Path("/tmp/continuity_acquisition/sim_server.py")]
    paths+=sorted((R/"templates").glob("*.npz"));assert len(list((R/"templates").glob("*.npz")))==8
    v={str(x):sha(x) for x in paths};f=R/"native_lock.json"
    if f.exists():assert json.loads(f.read_text())==v
    else:write_json(f,v)
    lock=sha(f);actor=Actor().cuda().eval();actor.load_state_dict(torch.load(G/"input/predictive_11.pt",weights_only=True))
    asset=AnchorAssets();vis=image();proj=VisualStream(None,BASE/"inputs/projections.npz","cuda");txt=words()
    w=json.loads((G/"input/new_words.json").read_text())
    with np.load(G/"input/new_language.npz") as d:ex=torch.tensor((d["tokens"]*d["mask"][...,None]).sum(1)/d["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    sim=Sim(port=22518,server=str(R/"code/server.py"),log=str(R/"logs/sim.log"))
    try:
        for case in p["cohort"]:
            if case["suite"]=="90":j=next(i for i,a in enumerate(w) if a["task"]==case["task"]);goal=ex[j:j+1]
            else:j=asset.task_id(case["instruction"]);goal=txt[j:j+1]
            with np.load(R/"templates"/(case["target"]+".npz")) as z:ref={k:z[k] for k in z.files}
            for m in p["variants"]:
                tag=f'{case["suite"]}_{case["task"]}_{case["init"]}_{m}'
                if not (R/"receipts"/(tag+".json")).exists():trial(sim,asset,vis,proj,actor,goal,case,m,ref,lock)
    finally:sim.close()
    (R/"COMPLETE").write_text(str(time.time()))
if __name__=="__main__":main()
