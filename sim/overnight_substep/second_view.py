"""Observe the same controlled object displacement from the exterior and wrist cameras."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from capture import OffScreenRenderEnv, benchmark, get_libero_path, macros, IMAGE_CONVENTION_MAPPING
from render_scale import save,to_float
from local_map import frames


def dense(sim,camera):
    a=sim.render(camera_name=camera,width=896,height=896,depth=False)
    return to_float(np.ascontiguousarray(a[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1]))


def run(root):
    base=root/"local_map"
    out=root/"second_view";out.mkdir(exist_ok=True)
    spec=json.loads((base/"protocol.json").read_text())
    cases={c["id"]:c for c in json.loads((root/"protocol.json").read_text())["cases"]}
    sel=np.r_[0,np.arange(27,79)].astype(int)
    design=dict(cases=spec["cases"],radii_m=[.0005,.002],offset_indices=sel.tolist(),parent=hashlib.sha256((base/"protocol.json").read_bytes()).hexdigest(),
               selection="All eight local object probes and their 0.5 and 2 mm grids. Restore the same poses and reference lift. Render actual wrist camera at 896, preserve fractional RGB at 224. Use newly recorded paired front and wrist frames. Repeat the original front rendering order, record pixel agreement against the previous capture, and require bitwise state agreement between the front pass and the wrist pass. Native intrinsics and extrinsics are unchanged.",
               comparison="Apply identical frozen cameras independently to exterior and wrist. Fit three physical axis derivatives and predict physical offsets on held-out diagonals from each view, concatenated raw views, and concatenated views normalized once by their own axial RMS sensitivity at the center. A silent view contributes zero. Compare forward and inverse error, axis conditioning, depth-axis error and alignment of the weakest singular direction to the true exterior viewing ray. These are local calibration tests, with ground-truth axes available for estimating the derivative, never motor training.",
               code={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ("second_view.py","view_score.py")})
    protocol=out/"protocol.json"
    if protocol.exists():assert json.loads(protocol.read_text())==design
    else:save(protocol,design)
    suites={"10":"libero_10","goal":"libero_goal","object":"libero_object","spatial":"libero_spatial"}
    for name in spec["cases"]:
        dst=out/(name+".npz")
        if dst.exists():continue
        c=cases[name]
        with np.load(base/f"object_{name}.npz") as f:
            obj=f["object_name"].item();expected=f["fine"][sel];all_offsets=f["offsets"];offsets=all_offsets[sel]
        suite=benchmark.get_benchmark_dict()[suites[c["suite"]]]();task=suite.get_task(c["task"])
        random.seed(0);np.random.seed(0)
        outer=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"),task.problem_folder,task.bddl_file),camera_widths=256,camera_heights=256)
        try:
            outer.seed(0);outer.reset();outer.set_init_state(suite.get_task_init_states(c["task"])[c["init"]])
            for _ in range(10):outer.step([0.]*6+[-1.])
            with np.load(root/"source"/(name+".npz")) as f:
                for a in f["a"][:c["onsets"][0]]:outer.step(a)
            env=outer.env;sim=env.sim;sim.forward();data=sim.data
            joint=env.objects_dict[obj].joints[0];q=data.get_joint_qpos(joint).copy()
            original=data.qpos.copy();vel=data.qvel.copy();now=data.time
            rays={};wrist=[];front=[];state=[];deviation=[]
            def pose(delta):
                p=q.copy();p[:3]+=delta+[0,0,.02]
                data.set_joint_qpos(joint,p);sim.forward()
                return p
            def fingerprint():
                h=hashlib.sha256()
                for v in (data.qpos,data.qvel,data.cam_xpos,data.cam_xmat,data.geom_xpos,data.geom_xmat):
                    h.update(np.ascontiguousarray(v).tobytes())
                return h.hexdigest()
            for j,delta in enumerate(all_offsets):
                pose(delta)
                _,actual=frames(sim)
                if j in sel:
                    i=len(front)
                    front.append(actual)
                    deviation.append([int(np.any(actual!=expected[i],axis=-1).sum()),float(abs(actual-expected[i]).max())])
                    state.append(fingerprint())
            for i,d in enumerate(offsets):
                p=pose(d)
                assert fingerprint()==state[i],(name,i)
                wrist.append(dense(sim,"robot0_eye_in_hand"))
                if not i:
                    for key,cam in (("front","agentview"),("wrist","robot0_eye_in_hand")):
                        axis=p[:3]-data.cam_xpos[sim.model.camera_name2id(cam)]
                        rays[key]=axis/np.linalg.norm(axis)
            data.qpos[:]=original;sim.forward()
            assert np.array_equal(data.qvel,vel) and data.time==now
            with dst.with_suffix(".part").open("wb") as f:np.savez_compressed(f,wrist=np.stack(wrist),front=np.stack(front),offsets=offsets,front_differences=np.array(deviation),state_sha=np.array(state),
                front_ray=rays["front"],wrist_ray=rays["wrist"],identical_front=sum(row[0]==0 for row in deviation),object_name=obj)
            dst.with_suffix(".part").replace(dst);print(name,obj,len(front),sum(row[0]==0 for row in deviation),max(row[1] for row in deviation),flush=True)
        finally:outer.close()


if __name__=="__main__":run(Path(sys.argv[1]))
