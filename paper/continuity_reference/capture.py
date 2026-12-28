"""Create source-only object annotations and independently labelled calibration images; no prospective test states."""
import json,sys
from pathlib import Path
import numpy as np
R=Path("/tmp/continuity_reference");A=Path("/tmp/continuity_acquisition")
sys.path.insert(0,"/tmp/continuity_pose/code")
from calibrate import open_env,sim
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix,get_camera_intrinsic_matrix


def render_source(c,src,init,mask_needed):
    src=dict(src,init=init);e,obs=open_env(src)
    try:
        native=e.env;m=native.sim.model;t=c["target"];j=sim.free_objects(native)[t][0]
        obj=native.objects_dict[t];ids=[m.geom_name2id(n) for n in set(obj.contact_geoms)|set(obj.visual_geoms)]
        raw=native.sim.render(width=256,height=256,camera_name="agentview",segmentation=True)
        raw=raw[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1]
        mask=np.isin(raw[:,:,1],ids)&(raw[:,:,0]==5)
        assert mask.any(),(t,ids,np.unique(raw[:,:,0]))
        image,q,_=sim.pack(obs);xy=np.array(native.sim.data.get_joint_qpos(j)[:3]).copy()
        ext=get_camera_extrinsic_matrix(native.sim,"agentview");intr=get_camera_intrinsic_matrix(native.sim,"agentview",256,256)
        return dict(img=image,mask=mask,center=xy,E=ext,K=intr)
    finally:e.close()


def main():
    p=json.loads((R/"protocol.json").read_text())
    for c in p["cases"]:
        key=c["source"];name=c["suite"]+"_"+str(c["task"])
        with np.load(A/"inputs"/(key+".npz")) as f:src={k:f[k] for k in ("init","task","suite","actions")}
        with np.load(A/"result"/(key+"__normal.npz")) as f:
            t=f["objects"].tolist().index(c["target"]);gr=f["grasp"][:,t];up=int(np.flatnonzero(gr&(f["rise"][:,t]>=.025))[0]);g=up
            while g>0 and gr[g-1]:g-=1
            ac=src["actions"];q=f["q"][:-1];assert len(ac)==len(q)
            op=np.flatnonzero(ac[up:,6]<0);release=int(up+op[0]) if len(op) else len(q)
        d=render_source(c,src,int(src["init"]),True)
        # Source target center is needed only for projection convention validation. Online height uses demonstration wrist.
        np.savez_compressed(R/"refs"/(name+".npz"),**d,q=q,action=ac,grasp=g,lift=up,release=release)
        for ini in p["validation_inits"]:
            v=render_source(c,src,ini,False)
            np.savez_compressed(R/"val"/(name+"_"+str(ini)+".npz"),**v)
        print(name,key,len(q),g,up,release,int(d["mask"].sum()),flush=True)
    (R/"CAPTURED").write_text("complete\n")

if __name__=="__main__":main()
