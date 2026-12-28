"""Sample the existing MuJoCo integrator during an unmodified robot control call."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0,"/workspace/sim/LIBERO")
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING


def render(env):
    raw=env.sim.render(camera_name="agentview",width=256,height=256,depth=False)
    return np.ascontiguousarray(raw[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1])


def replay(case,actions,instrument):
    random.seed(0);np.random.seed(0)
    suite={"10":"libero_10","goal":"libero_goal","object":"libero_object","spatial":"libero_spatial"}[case["suite"]]
    b=benchmark.get_benchmark_dict()[suite]();t=b.get_task(case["task"])
    outer=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"),t.problem_folder,t.bddl_file),camera_heights=256,camera_widths=256)
    try:
        outer.seed(0);outer.reset();obs=outer.set_init_state(b.get_task_init_states(case["task"])[case["init"]])
        for _ in range(10):obs,*_=outer.step([0.]*6+[-1.])
        env=outer.env;sim=env.sim;r=env.robots[0]
        entry=np.ascontiguousarray(obs["agentview_image"][::-1,::-1])
        obs_render_error=float(np.abs(render(env).astype(int)-entry).mean()) if instrument else None
        start_hash=hashlib.sha256(entry.tobytes()).hexdigest()
        needed={k for start in case["onsets"] for k in range(start,start+6)}
        original=env._pre_action; frames=[];times=[];xyz=[];jaw=[];ticks=[];ncontacts=[]
        every=[];poses=[];images=[];origin=sim.data.time
        for tick,cmd in enumerate(actions):
            poses.append(np.r_[obs["robot0_eef_pos"],obs["robot0_gripper_qpos"]])
            images.append(hashlib.sha256(np.ascontiguousarray(obs["agentview_image"][::-1,::-1]).tobytes()).hexdigest())
            if instrument and tick in needed:
                def sample(a,policy_step=False):
                    # Base environment calls sim.forward() immediately before this hook at the current solver time.
                    px=render(env)
                    compact=Image.fromarray(px).resize((224,224),Image.BICUBIC)
                    frames.append(np.asarray(compact));times.append(float(sim.data.time-origin));ticks.append(tick)
                    xyz.append(sim.data.site_xpos[r.eef_site_id].copy());jaw.append(sim.data.qpos[r._ref_gripper_joint_pos_indexes].copy())
                    ncontacts.append(int(sim.data.ncon))
                    return original(a,policy_step)
                env._pre_action=sample
            else:env._pre_action=original
            obs,*_=outer.step(cmd)
            every.append(np.r_[sim.data.time,sim.data.qpos.copy(),sim.data.qvel.copy()])
        result=dict(native_solver=np.stack(every),native_pose=np.stack(poses),native_rgb_sha=np.array(images),
            start_rgb_sha=start_hash,solver_dt=float(env.model_timestep),control_dt=float(env.control_timestep))
        if instrument:result.update(rgb=np.stack(frames),seconds=np.array(times),native_tick=np.array(ticks),xyz=np.stack(xyz),finger=np.stack(jaw),
            contacts=np.array(ncontacts),render_vs_observation_mae=obs_render_error)
        return result
    finally:outer.close()


def run(root):
    spec=json.loads((root/"protocol.json").read_text());out=root/"capture";out.mkdir(exist_ok=True)
    for case in spec["cases"]:
        dst=out/(case["id"]+".npz")
        if dst.exists():continue
        with np.load(root/"source"/dst.name) as f:a=f["a"];q=f["q"];img=f["img"]
        base=replay(case,a,False);seen=replay(case,a,True)
        for key in ("native_solver","native_pose","native_rgb_sha","start_rgb_sha"):
            assert np.array_equal(base[key],seen[key]),(case["id"],key)
        assert abs(seen["control_dt"]/.05-1)<1e-6 and seen["render_vs_observation_mae"]<1.0, (case["id"],seen["render_vs_observation_mae"])
        seen["source_pose_max_mm"]=1000*np.abs(seen["native_pose"]-q[:,[0,1,2,6,7]]).max()
        seen["source_images_equal"]=int((img.astype(str)==seen["native_rgb_sha"].astype(str)).sum())
        seen["replayed_controls"]=len(q)
        seen["native_twins_exact"]=True
        with dst.with_suffix(".part").open("wb") as handle:np.savez_compressed(handle,**seen)
        dst.with_suffix(".part").replace(dst)
        print(case["id"],len(seen["rgb"]),seen["solver_dt"],seen["source_pose_max_mm"],flush=True)
    (root/"capture.complete").write_text("16 paired solver replays\n")


if __name__=="__main__":run(Path(sys.argv[1]))
