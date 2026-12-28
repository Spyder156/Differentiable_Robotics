"""Collect one genuine trajectory per object and physically verify its transform and angular sign."""
from pathlib import Path
import json,sys,os,random
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from pose_math import quat_wxyz,anchor,controller
A=Path("/tmp/continuity_acquisition");R=Path("/tmp/continuity_pose")
sys.path.insert(0,str(A));sys.argv=[sys.argv[0],str(A)]
import native_probe as sim


def open_env(src):
    suite,idx,ini=str(src["suite"]),int(src["task"]),int(src["init"]);sn=sim.SUITES[suite]
    if sn not in sim.SUITE_CACHE:sim.SUITE_CACHE[sn]=sim.BENCH[sn]()
    ts=sim.SUITE_CACHE[sn];t=ts.get_task(idx);random.seed(0);np.random.seed(0)
    e=sim.OffScreenRenderEnv(bddl_file_name=os.path.join(sim.get_libero_path("bddl_files"),t.problem_folder,t.bddl_file),camera_heights=256,camera_widths=256)
    e.seed(0);e.reset();o=e.set_init_state(ts.get_task_init_states(idx)[ini])
    for _ in range(10):o,_,_,_=e.step([0.]*6+[-1.])
    return e,o


def site_rotation(e):return np.array(e.env.sim.data.site_xmat[e.env.robots[0].eef_site_id]).reshape(3,3).copy()


def capture(name,key):
    with np.load(A/"inputs"/(key+".npz")) as z:src={k:z[k] for k in ("suite","task","init","actions")}
    with np.load(A/"result"/(key+"__normal.npz")) as z:
        oi=z["objects"].tolist().index(name);gr=z["grasp"][:,oi];up=int(np.flatnonzero(gr&(z["rise"][:,oi]>=.025))[0])
        g=up
        while g>0 and gr[g-1]:g-=1
        begin=max(0,g-30);end=min(len(src["actions"]),up+17);expected=z["q"];fingerprint=str(z["sim_start"])
    e,obs=open_env(src);assert sim.seal(e,obs)==fingerprint
    original=sim.free_objects(e.env);joint=original[name][0];native=e.env
    poses=[];rotations=[];qs=[];obsrot=[];template=None
    try:
        for i in range(end):
            _,q,_=sim.pack(obs);assert np.array_equal(q,expected[i])
            if i>=begin:
                if template is None:template=np.array(native.sim.data.get_joint_qpos(joint)).copy()
                pos,rot=anchor(template);s=site_rotation(e)
                poses.append(rot.inv().apply(q[:3]-pos));rotations.append((rot.inv()*Rot.from_matrix(s)).as_rotvec());qs.append(q.copy())
                obsrot.append((Rot.from_matrix(s)*Rot.from_rotvec(q[3:6]).inv()).magnitude())
            obs,_,_,_=e.step(src["actions"][i].astype(np.float64).tolist())
    finally:e.close()
    ref={"local_xyz":np.array(poses),"local_omega":np.array(rotations),"action":src["actions"][begin:end],
         "source_anchor":template,"begin":begin,"end":end,"src":key}
    np.savez_compressed(R/"templates"/(name+".npz"),**ref)
    # Execute the retargeting code end-to-end, from the genuine source prefix, against the true simulator.
    e,obs=open_env(src);assert sim.seal(e,obs)==fingerprint
    step_err=[];cmd_err=[];wrist_err=[];ang_err=[];grasp=False;lift=False
    joint,ori=sim.free_objects(e.env)[name]
    try:
        for i in range(end):
            _,q,_=sim.pack(obs);orig=src["actions"][i]
            if i<begin:act=orig
            else:
                if i==begin:cur=np.asarray(e.env.sim.data.get_joint_qpos(joint)).copy()
                j=i-begin;rot=site_rotation(e)
                act,wp,wo=controller(ref,cur,j,q,rot,24+j,"pose",orig)
                cmd_err.append(float(np.max(np.abs(orig-act))));wrist_err.append(float(np.linalg.norm(wp-q[:3])));ang_err.append(float((wo*Rot.from_matrix(rot).inv()).magnitude()))
                step_err.append(float(np.max(np.abs(q-expected[i]))))
            obs,_,_,_=e.step(np.asarray(act,np.float64).tolist());o=e.env._check_grasp(e.env.robots[0].gripper,e.env.objects_dict[name])
            grasp|=bool(o);lift|=bool(o and e.env.sim.data.get_joint_qpos(joint)[2]-ori[2]>=.025)
    finally:e.close()
    return dict(target=name,source=key,begin=begin,end=end,grasp=grasp,lift=lift,max_command_abs=max(cmd_err),max_state_abs=max(step_err),
                max_wrist_error_mm=1000*max(wrist_err),max_site_angle_error_rad=max(ang_err),max_eef_obs_vs_controlled_site_rad=max(obsrot))


def axis_check(src):
    result=[]
    for j in range(3):
        for sign in (-1,1):
            e,obs=open_env(src)
            try:
                r0=Rot.from_matrix(site_rotation(e));a=np.zeros(7);a[3+j]=sign*.10;a[6]=-1
                for _ in range(6):obs,_,_,_=e.step(a.tolist())
                result.append(dict(axis=j,sign=sign,measured_world_delta=(Rot.from_matrix(site_rotation(e))*r0.inv()).as_rotvec().tolist()))
            finally:e.close()
    return result


def main():
    p=json.loads((R/"protocol.json").read_text());(R/"templates").mkdir(exist_ok=True)
    records=[capture(n,k) for n,k in p["source"].items()]
    with np.load(A/"inputs"/(next(iter(p["source"].values()))+".npz")) as z:axis=axis_check(z)
    ok=all(v["sign"]*v["measured_world_delta"][v["axis"]]>.025 for v in axis)
    ans=dict(objects=records,axis_checks=axis,axes_positive=ok,all_grasp=all(v["grasp"] for v in records),all_held_lift=all(v["lift"] for v in records))
    (R/"calibration.json").write_text(json.dumps(ans,indent=2)+"\n")
    if not(ok and ans["all_grasp"] and ans["all_held_lift"]):raise ValueError("Invalid source frame/control follower; investigate before native test")
    print(json.dumps(ans),flush=True)
if __name__=="__main__":main()
