"""Single-window privileged translation/closure intervention on a live frozen ACT."""
import os,sys,time,json,hashlib
from collections import deque
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
G=Path("/tmp/continuity_grip");R=Path("/tmp/continuity_approach")
sys.path.insert(0,str(G/"code"))
from live import BASE,H,image,words,VisualStream,Sim,AnchorAssets,Actor,history,sha,write_json


def desired(pose,offset):
    return np.asarray(pose[:3])+Rotation.from_quat(pose[[4,5,6,3]]).apply(offset)


def onset(ideal,hand):
    # Full case/horizon registered before test. Baseline future provides one shared
    # independently computed opportunity for all four interventions on this case.
    stop=min(160,max(8,len(hand)-70))
    if stop<8:return 0
    idx=np.arange(8,min(stop+1,len(hand)));dist=np.linalg.norm(ideal[idx]-hand[idx],axis=1)
    eligible=idx[dist<=.14]
    return int(eligible[0] if len(eligible) else idx[np.argmin(dist)])


@torch.inference_mode()
def run_one(sim,asset,vis,proj,actor,goal,case,mode,offset,lock):
    caseid=f'{case["suite"]}_{case["task"]}_{case["init"]}';tag=caseid+"_"+mode
    rout=R/"routing";timing=rout/(caseid+"_timing.json");sham=rout/(caseid+"_combined.npz")
    start_control=-1 if mode=="parent" else json.loads(timing.read_text())["onset"]
    reference=None
    if mode=="rotated_close":
        with np.load(sham) as f:reference=f["command"]
    sign=1 if hashlib.sha256(caseid.encode()).digest()[0]%2 else -1
    obs=sim.fresh_reset(case["suite"],case["task"],case["init"]);fingerprint=sim.fingerprint()
    camera=hashlib.sha256(obs["img"].tobytes()+obs["state"].tobytes()).hexdigest()
    assert asset._clean(obs["task"])==asset._clean(case["instruction"])
    h=deque(maxlen=H);prev=torch.zeros(1,7,device="cuda");qlog=[];rgb=[];fr=[];u=[];v=[];ideal=[];obj=[];calls=[];anch=None;used=0
    T=int(obs["max_steps"])
    for t in range(T):
        im=obs["img"];q=torch.as_tensor(obs["state"],device="cuda")[None]
        pos=np.asarray(obs["privileged_subject_pose"][case["target"]]);center=desired(pos,offset)
        ideal.append(center.copy());obj.append(pos.copy())
        z=vis(proj.from_raw(asset.vision_batch([im]))).half().float()[:,None]
        h.append(actor.observe(z,q[:,None],prev[:,None],goal)[:,0].float())
        if t%10==0:
            with torch.autocast("cuda",dtype=torch.bfloat16):seq,_,_=actor.plan(history(h))
            seq=seq.float();calls.append(t)
        ordinary=actor.native(seq[:,t%10])[0].cpu().numpy();act=ordinary.copy()
        phase=t-start_control
        if mode!="parent" and 0<=phase<70:
            used+=1
            if mode in ("xyz","xyz_close"):
                # Pin the final target position before lifting; do not chase a held object's ascent.
                if phase<=51:anch=center.copy()
                target=center.copy() if phase<=51 else anch.copy()
                target[2]+=.06 if phase<16 else .07 if phase>=52 else 0.
                act[:3]=np.clip(14*(target-obs["state"][:3]),-.8,.8)
            if mode=="rotated_close":
                vec=reference[min(phase,len(reference)-1)]
                act[:3]=[-sign*vec[1],sign*vec[0],vec[2]]
            if mode in ("close","xyz_close","rotated_close"):act[6]=-1 if phase<38 else 1
        assert np.array_equal(act[3:6],ordinary[3:6])
        if mode in ("parent","close"):assert np.array_equal(act[:6],ordinary[:6])
        if mode in ("parent","xyz"):assert act[6]==ordinary[6]
        if t%12==0:fr.append(t);rgb.append(im[::2,::2].copy())
        qlog.append(obs["state"]);u.append(act);v.append(ordinary)
        obs=sim.step(act);prev=torch.tensor(act[None],device="cuda")
        if obs["success"]:break
    fr.append(t+1);rgb.append(obs["img"][::2,::2].copy());qlog=np.asarray(qlog);u=np.asarray(u);ideal=np.asarray(ideal)
    sim._send({"cmd":"end_metrics"});m=sim._recv();met={k:a.astype(np.float32) if k in ("pad","pos","center","rise") else a.astype(bool) for k,a in m["fields"].items()}
    if mode=="parent":write_json(timing,dict(onset=onset(ideal,qlog[:,:3]),source=tag))
    if mode=="xyz_close":
        assert used>0
        np.savez(sham,command=u[start_control:start_control+used,:3])
    p=R/"outbox"/(tag+".npz");tmp=p.with_suffix(".part")
    with tmp.open("wb") as f:np.savez_compressed(f,**met,**case,mode=mode,lock=lock,initial=fingerprint,camera=camera,steps=len(u),goal=bool(obs["success"]),applied=u,
        nominal=np.array(v),q=qlog,issued=calls,grasp_point=ideal,object_pose=np.asarray(obj),onset=start_control,window_controls=used,rotation_sign=sign,
        src_sham_len=0 if reference is None else len(reference),objects=np.asarray(m["objects"]),terminals=np.asarray(m["terminals"],int),receivers=np.asarray(m["receivers"],int),
        goal_clauses=json.dumps(m["goals"]),rgb=rgb,frames=fr)
    tmp.replace(p);write_json(R/"receipts"/(tag+".json"),dict(file=p.name,size=p.stat().st_size,sha256=sha(p)))
    print(tag,len(u),int(obs["success"]),"intervention",start_control,used,flush=True)


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    p=json.loads((R/"protocol.json").read_text());ref=json.loads((R/"reference.json").read_text())
    paths=[R/"protocol.json",R/"reference.json",R/"code/native.py",R/"code/priv_server.py",R/"code/reference.py",
        G/"code/live.py",G/"code/server.py",G/"input/predictive_11.pt",G/"input/new_language.npz",G/"input/new_words.json",BASE/"code/policy.py",BASE/"code/study.py",BASE/"inputs/predictive.pt",
        BASE/"inputs/projections.npz",BASE/"inputs/text_clip.npz",Path("/tmp/continuity_acquisition/native_probe.py"),Path("/tmp/continuity_acquisition/sim_server.py")]
    lock=R/"native_lock.json";v={str(x):sha(x) for x in paths}
    if lock.exists():assert json.loads(lock.read_text())==v
    else:write_json(lock,v)
    seal=sha(lock);actor=Actor().cuda().eval();actor.load_state_dict(torch.load(G/"input/predictive_11.pt",weights_only=True))
    asset=AnchorAssets();vis=image();proj=VisualStream(None,BASE/"inputs/projections.npz","cuda");txt=words()
    nn=json.loads((G/"input/new_words.json").read_text())
    with np.load(G/"input/new_language.npz") as d:ex=torch.tensor((d["tokens"]*d["mask"][...,None]).sum(1)/d["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    sim=Sim(port=22518,server=str(R/"code/priv_server.py"),log=str(R/"logs/sim.log"))
    try:
        for c in p["cohort"]:
            if c["suite"]=="90":j=next(i for i,n in enumerate(nn) if n["task"]==c["task"]);goal=ex[j:j+1]
            else:j=asset.task_id(c["instruction"]);goal=txt[j:j+1]
            for mode in p["variants"]:
                tag=f'{c["suite"]}_{c["task"]}_{c["init"]}_{mode}'
                if not (R/"receipts"/(tag+".json")).exists():run_one(sim,asset,vis,proj,actor,goal,c,mode,ref["offsets"][c["target"]],seal)
    finally:sim.close()
    (R/"COMPLETE").write_text(str(time.time()))
if __name__=="__main__":main()
