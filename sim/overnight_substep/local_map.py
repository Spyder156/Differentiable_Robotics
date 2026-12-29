"""Measure visual responses to known 3D infinitesimal-like camera and object pose offsets."""
import hashlib
import itertools
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from capture import OffScreenRenderEnv, benchmark, get_libero_path, macros, IMAGE_CONVENTION_MAPPING
from render_scale import save, to_float


def frames(sim):
    result=[]
    for n in (256,896):
        raw=sim.render(camera_name="agentview",width=n,height=n,depth=False)
        im=np.ascontiguousarray(raw[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1])
        result.append(np.asarray(Image.fromarray(im).resize((224,224),Image.BICUBIC)) if n==256 else to_float(im))
    return result


def record(root):
    out=root/"local_map"
    out.mkdir(exist_ok=True)
    parent=json.loads((root/"protocol.json").read_text())
    cases={}
    for c in parent["cases"]:
        cases.setdefault((c["suite"],c["task"]),c)
    axes=np.r_[np.eye(3),-np.eye(3)]
    diag=np.array([v for v in itertools.product((-1,0,1),repeat=3) if np.count_nonzero(v)>1],dtype=float)
    diag/=np.linalg.norm(diag,axis=1,keepdims=True)
    dirs=np.concatenate((axes,diag))
    radii=[.0001,.0005,.002,.008]
    offsets=np.concatenate([np.zeros((1,3))]+[r*dirs for r in radii])
    design=dict(cases=[c["id"] for c in cases.values()],radii_m=radii,directions=dirs.tolist(),
                protocol="First case per instruction, scene at the first previously locked onset. Hold robot, velocities and environment time fixed. Locally translate either the physical exterior camera or one native free-joint object. For the isolated object calibration only, raise its reference center by 20 mm to provide vertical travel. Select the first named movable goal subject, otherwise the alphabetically first free object. Record any occlusions or zero features. These are controlled rendered poses, separate from executed manipulation trajectories.",
                estimator="Independently at each radius, estimate the full visual Jacobian with symmetric differences on all three physical Cartesian axes. Predict the actual full feature displacement on 20 unobserved diagonal directions at that radius. Report relative prediction error, directional cosine, three singular values, and physical displacement reconstruction by pseudoinverse. Compare with the zero displacement baseline (relative error 1) and the equally trained spatial-semantic camera. Native integer 256-to-224 and fraction-preserving 896-to-224 image pipelines are measured separately. No frequencies, human annotations or interventions enter training.",
                code={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ("local_map.py","local_score.py")})
    lock=out/"protocol.json"
    if lock.exists():assert json.loads(lock.read_text())==design
    else:save(lock,design)
    suites={"10":"libero_10","goal":"libero_goal","object":"libero_object","spatial":"libero_spatial"}
    for case in cases.values():
        name=case["id"]
        if all((out/f"{subject}_{name}.npz").exists() for subject in ("object","observer")):continue
        random.seed(0);np.random.seed(0)
        suite=benchmark.get_benchmark_dict()[suites[case["suite"]]]();task=suite.get_task(case["task"])
        outer=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"),task.problem_folder,task.bddl_file),camera_widths=256,camera_heights=256)
        try:
            outer.seed(0);outer.reset();outer.set_init_state(suite.get_task_init_states(case["task"])[case["init"]])
            for _ in range(10):outer.step([0.]*6+[-1.])
            with np.load(root/"source"/(name+".npz")) as trace:
                for act in trace["a"][:case["onsets"][0]]:outer.step(act)
            env=outer.env;sim=env.sim;model=sim.model;data=sim.data;sim.forward()
            cid=model.camera_name2id("agentview")
            body=int(model.cam_bodyid[cid]);rot=data.body_xmat[body].reshape(3,3).copy()
            camera0=model.cam_pos[cid].copy();world0=data.cam_xpos[cid].copy();qpos=data.qpos.copy();qvel=data.qvel.copy();time=float(data.time)
            movable={}
            for obj,desc in env.objects_dict.items():
                if len(desc.joints)==1:
                    joint=desc.joints[0];pose=np.asarray(data.get_joint_qpos(joint)).copy()
                    if pose.shape==(7,):movable[obj]=(joint,pose)
            goal=sorted({v[1] for v in env.parsed_problem["goal_state"] if len(v)>1 and v[1] in movable})
            obj=(goal or sorted(movable))[0];joint,orig=movable[obj]
            original_img=frames(sim)[0]
            for subj in ("observer","object"):
                file=out/f"{subj}_{name}.npz"
                if file.is_file():continue
                align=[];native=[];fine=[]
                for d in offsets:
                    if subj=="observer":
                        model.cam_pos[cid]=camera0+rot.T@d
                    else:
                        target=orig.copy();target[:3]+=d+[0,0,.020]
                        data.set_joint_qpos(joint,target)
                    sim.forward()
                    actual=data.cam_xpos[cid]-world0 if subj=="observer" else data.get_joint_qpos(joint)[:3]-orig[:3]-[0,0,.020]
                    align.append(float(np.max(np.abs(actual-d))))
                    n,f=frames(sim);native.append(n);fine.append(f)
                model.cam_pos[cid]=camera0;data.qpos[:]=qpos;sim.forward()
                assert np.array_equal(data.qvel,qvel) and data.time==time and np.array_equal(data.qpos,qpos)
                assert np.array_equal(frames(sim)[0],original_img) and max(align)<1e-8,(name,subj,max(align))
                with file.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f,native=np.stack(native),fine=np.stack(fine),offsets=offsets,subject=subj,object_name=obj,
                                        goal_subject=bool(goal),max_pose_error=max(align),restored_scene=True,seconds=time)
                file.with_suffix(".part").replace(file);print(name,subj,obj,max(align),flush=True)
        finally:outer.close()
    (out/"capture.complete").write_text("Sixteen restored local pose calibrations.\n")


if __name__=="__main__":record(Path(sys.argv[1]))
