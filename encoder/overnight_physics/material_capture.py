"""Acquire physical correspondences without passing a target or simulator state to the visual model."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("PYOPENGL_PLATFORM","egl")
os.environ.setdefault("LIBERO_CONFIG_PATH","/workspace/sim/cfg")
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
from robosuite.utils.camera_utils import get_camera_transform_matrix,get_camera_segmentation,get_real_depth_map

S=224
# Source grid is always in deployed camera coordinates.  Four real pixel rays per 14x14 patch.
r,c,dr,dc=np.meshgrid(np.arange(16),np.arange(16),[3,10],[3,10],indexing="ij")
x=(14*c+dc).ravel();y=(14*r+dr).ravel()
raw_step=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]


def hashed(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def snapshot(sim):
    rgb,d=sim.render(camera_name="agentview",height=S,width=S,depth=True)
    seg=get_camera_segmentation(sim,"agentview",S,S)
    M=get_camera_transform_matrix(sim,"agentview",S,S)
    return dict(rgb=np.ascontiguousarray(rgb[::raw_step][::-1,::-1]),depth=get_real_depth_map(sim,d[::-1]),geom=seg[...,1].copy(),
                kind=seg[...,0].copy(),M=M,geom_p=sim.data.geom_xpos.copy(),geom_R=sim.data.geom_xmat.copy().reshape(-1,3,3))


def flow(a,b):
    # OpenCV render origin top left. Network convention rotates the robosuite observation by 180 degrees.
    u=S-1-x;v=y if raw_step==1 else S-1-y
    z=a["depth"][v,u].reshape(-1);g=a["geom"][v,u];ids=np.clip(g,0,len(a["geom_p"])-1)
    uvz=np.stack([u*z,v*z,z,np.ones_like(z)],1)
    world=(uvz@np.linalg.inv(a["M"]).T)[:,:3]
    local=np.einsum("ni,nij->nj",world-a["geom_p"][ids],a["geom_R"][ids])
    moved=np.einsum("nij,nj->ni",b["geom_R"][ids],local)+b["geom_p"][ids]
    p=moved@b["M"][:3,:3].T+b["M"][:3,3];zz=p[:,2];px=p[:,0]/np.maximum(zz,1e-6);py=p[:,1]/np.maximum(zz,1e-6)
    ix=np.clip(px.round().astype(int),0,S-1);iy=np.clip(py.round().astype(int),0,S-1)
    good=(a["kind"][v,u]==5)&(g>=0)&(g<len(a["geom_p"]))&(zz>0)&(px>=0)&(py>=0)&(px<S-1)&(py<S-1)
    good &= (g==b["geom"][iy,ix])&(np.abs(b["depth"][iy,ix]-zz)<.006+.01*zz)
    fx=(S-1-px)-x;fy=(py if raw_step==1 else S-1-py)-y
    out=np.stack([fx,fy],1)
    out[~good]=0
    dest=b["rgb"][iy if raw_step==1 else S-1-iy,S-1-ix]
    err=np.abs(dest.astype(float)-a["rgb"][y,x]).mean(1)
    ref=np.abs(b["rgb"][y,x].astype(float)-a["rgb"][y,x]).mean(1)
    moving=good & (np.linalg.norm(out,axis=1)>=.35)
    return (out.reshape(16,16,4,2).astype(np.float16),good.reshape(16,16,4),np.array([moving.sum(),err[moving].sum(),ref[moving].sum(),good.sum()]))


def contact_maps(native):
    model=native.sim.model;names={}
    for name,obj in native.objects_dict.items():
        if len(obj.joints)!=1 or np.array(native.sim.data.get_joint_qpos(obj.joints[0])).shape!=(7,):continue
        names[name]={model.geom_name2id(g) for g in obj.contact_geoms}
    finger={model.geom_name2id(g) for g in native.robots[0].gripper.contact_geoms}
    return names,finger


def actual_flags(native,objects,fingers):
    contacted=set()
    for k in range(native.sim.data.ncon):
        co=native.sim.data.contact[k];a,b=int(co.geom1),int(co.geom2)
        if a in fingers:contacted.add(b)
        if b in fingers:contacted.add(a)
    contact=any(contacted&ids for ids in objects.values())
    grasp=any(native._check_grasp(native.robots[0].gripper,native.objects_dict[k]) for k in objects)
    return contact,grasp


def capture(root,item,bench):
    dest=root/"material_data"/(item["key"]+".npz")
    if dest.exists():return
    random.seed(0);np.random.seed(0)
    suite=bench["libero_"+item["suite"]]()
    task=suite.get_task(item["task"]);path=os.path.join(get_libero_path("bddl_files"),task.problem_folder,task.bddl_file)
    env=OffScreenRenderEnv(bddl_file_name=path,camera_heights=S,camera_widths=S)
    try:
        env.seed(0);env.reset();states=suite.get_task_init_states(item["task"])
        assert item["init"]<len(states)
        ob=env.set_init_state(states[item["init"]])
        for _ in range(10):ob,_,_,_=env.step([0.]*6+[-1.])
        with np.load(root/item["tape"]) as f:a=f["a" if "a" in f else "action"][:item["length"]]
        centers=item["sample_reference"];pairs=[(s,s+h) for s in centers for h in (1,2,4,8)]
        need=sorted({t for p in pairs for t in p});ix={t:j for j,t in enumerate(need)}
        native=env.env;sim=native.sim;objects,fingers=contact_maps(native)
        snapshots={};flags=[];q=[];opt=[];o=[];pixels=[]
        cid=sim.model.camera_name2id("agentview")
        shiftcenters=centers[::4]
        for t in range(len(a)+1):
            flags.append(actual_flags(native,objects,fingers))
            q.append(np.r_[ob["robot0_eef_pos"],ob["robot0_eef_quat"],ob["robot0_gripper_qpos"]])
            if t in ix:
                snap=snapshot(sim);snapshots[t]=snap
                pixels.append(float(np.abs(snap["rgb"].astype(float)-ob["agentview_image"][::-1,::-1]).mean()))
            if t in shiftcenters:
                q0=hashed(np.r_[sim.data.qpos,sim.data.qvel]);original=sim.model.cam_pos[cid].copy();warm=sim.data.qacc_warmstart.copy()
                # Convert a lateral camera displacement in world into the camera parent's coordinates.
                body=sim.model.cam_bodyid[cid];rb=sim.data.body_xmat[body].reshape(3,3)
                axis=sim.data.cam_xmat[cid].reshape(3,3)[:,0];sign=(-1)**shiftcenters.index(t)
                try:
                    sim.model.cam_pos[cid]=original+sign*.003*(rb.T@axis);sim.forward();alt=snapshot(sim)
                finally:
                    sim.model.cam_pos[cid]=original;sim.forward();sim.data.qacc_warmstart[:]=warm
                assert q0==hashed(np.r_[sim.data.qpos,sim.data.qvel])
                of,ov,_=flow(snapshots[t],alt);opt.append(alt["rgb"]);o.append(float(np.linalg.norm(of.astype(float),axis=-1)[ov].mean()))
            if t<len(a):ob,_,_,_=env.step(a[t].tolist())
        fw=[];bw=[];vf=[];vb=[];diag=[]
        for a0,b0 in pairs:
            f,v,d=flow(snapshots[a0],snapshots[b0]);r,w,_=flow(snapshots[b0],snapshots[a0])
            fw.append(f);vf.append(v);bw.append(r);vb.append(w);diag.append(d)
        ident,good,_=flow(snapshots[need[0]],snapshots[need[0]]);identity=float(np.abs(ident[good]).max())
        # Cached observations can precede MuJoCo's final forward refresh. Use the direct simultaneous
        # RGB/depth render for training and retain the full observation discrepancy for auditing.
        assert identity<.01,identity
        assert max(pixels)<5,("camera orientation or sim/observation alignment",max(pixels))
        tmp=dest.with_suffix(".part.npz");np.savez_compressed(tmp,rgb=np.stack([snapshots[k]["rgb"] for k in need]),ticks=np.array(need,np.int16),
            rgb_opt=np.stack(opt),opt_ticks=np.array(shiftcenters,np.int16),opt_px=np.array(o),pair=np.array(pairs,np.int16),
            forward=np.stack(fw),backward=np.stack(bw),valid_forward=np.stack(vf),valid_backward=np.stack(vb),
            photometric=np.stack(diag),q=np.stack(q).astype(np.float32),action=a.astype(np.float32),contact=np.array(flags,dtype=bool),
            identity_error=identity,render_mae=max(pixels),initial=hashed(states[item["init"]]),instruction=task.language)
        tmp.replace(dest);print(item["key"],np.sum(flags,0),np.array(diag).sum(0).round(1),np.mean(o),flush=True)
    finally:env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--part",type=int,default=0);p.add_argument("--total",type=int,default=1);p.add_argument("--limit",type=int);args=p.parse_args()
    root=args.root;(root/"material_data").mkdir(exist_ok=True)
    rows=json.loads((root/"results/material/protocol.json").read_text())["rows"][args.part::args.total]
    for item in rows[:args.limit]:capture(root,item,benchmark.get_benchmark_dict())
