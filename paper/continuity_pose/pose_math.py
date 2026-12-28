"""World-frame and object-relative transforms for the existing robosuite OSC pose controller."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

def quat_wxyz(q):
    return Rot.from_quat(np.asarray(q)[[1,2,3,0]])


def anchor(pose):
    return np.asarray(pose[:3]),quat_wxyz(pose[3:7])


def template_world(cur,ref,idx):
    o,r=anchor(cur)
    return o+r.apply(ref["local_xyz"][idx]),r*Rot.from_rotvec(ref["local_omega"][idx])


def transl(target,current,ref_action=None):
    error=target-current
    if np.linalg.norm(error)<2e-6:error=np.zeros(3)
    a=14*error+(ref_action if ref_action is not None else 0)
    return np.clip(a,-1,1)


def angular(target,current,ref_action=None):
    # Robosuite's OSC uses a world-frame delta orientation multiplied on the left.
    error=(target*current.inv()).as_rotvec()
    if np.linalg.norm(error)<2e-5:error=np.zeros(3)
    return np.clip(2*error+(ref_action if ref_action is not None else 0),-1,1)


def controller(ref,cur,idx,q,site,phase,mode,ordinary,sign=1,angular_ref=None):
    a=np.array(ordinary).copy();p,rot=template_world(cur,ref,idx)
    _,r=anchor(cur);_,s=anchor(ref["source_anchor"])
    mapping=r*s.inv();lead=phase<24
    ffa=np.zeros(3) if lead else mapping.apply(ref["action"][idx,:3])
    ffr=np.zeros(3) if lead else mapping.apply(ref["action"][idx,3:6])
    a[:3]=transl(p,q[:3],ffa);a[6]=-1 if lead else ref["action"][idx,6]
    if mode=="pose":a[3:6]=angular(rot,Rot.from_matrix(site),ffr)
    if mode=="angular_sham":
        w=angular_ref
        a[3:6]=[-sign*w[1],sign*w[0],w[2]]
    return a,p,rot
