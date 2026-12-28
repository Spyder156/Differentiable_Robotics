"""Isolated arrangement shift for the simulator only; agent-facing observations are ordinary RGB and proprio."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

def snapshot(native):
    ans={}
    for name,obj in native.objects_dict.items():
        if len(obj.joints)!=1:continue
        j=obj.joints[0];pose=np.array(native.sim.data.get_joint_qpos(j)).copy()
        if pose.shape==(7,):ans[name]=pose
    return ans

def apply(env,target,vector):
    native=env.env;a=snapshot(native);j=native.objects_dict[target].joints[0];v=a[target].copy()
    v[:2]+=np.asarray(vector);native.sim.data.set_joint_qpos(j,v);native.sim.forward()
    for _ in range(14):obs,_,_,_=env.step([0.]*6+[-1.])
    pos=snapshot(native);goal=[bool(native._eval_predicate(c)) for c in native.parsed_problem["goal_state"]]
    return obs,dict(pos={k:v.tolist() for k,v in pos.items()},flags=goal)

def compare(a,b,target,vector):
    pa=np.array(a["pos"][target]);pb=np.array(b["pos"][target]);diff=(pb[:3]-pa[:3])*1000
    drift=max([1000*float(np.linalg.norm(np.array(b["pos"][k])[:3]-np.array(v)[:3])) for k,v in a["pos"].items() if k!=target] or [0.])
    quat=lambda p:Rot.from_quat(p[[4,5,6,3]])
    deg=float(np.rad2deg((quat(pa)*quat(pb).inv()).magnitude())); err=float(np.linalg.norm(diff[:2]-1000*np.array(vector)))
    return dict(delta_mm=diff.tolist(),xy_error_mm=err,z_error_mm=abs(float(diff[2])),other_max_mm=drift,attitude_deg=deg,clauses_match=a["flags"]==b["flags"],
                feasible=bool(err<=8 and abs(diff[2])<=8 and drift<=6 and deg<=15 and a["flags"]==b["flags"]))
