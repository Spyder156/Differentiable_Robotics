"""Obtain local-frame wrist offsets at true grasp in independent successful recordings."""
import sys,hashlib,json,random,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
R=Path("/tmp/continuity_approach");A=Path("/tmp/continuity_acquisition")
sys.path.insert(0,str(A));sys.argv=[sys.argv[0],str(A)]
import native_probe as npb

def run():
    p=json.loads((R/"protocol.json").read_text());offsets={};entries=[]
    cases=sorted({k for ks in p["grasp_reference_sources"].values() for k in ks})
    for key in cases:
        src=np.load(A/"inputs"/(key+".npz"));a=np.load(A/"result"/(key+"__normal.npz"))
        suite=str(src["suite"]);task=int(src["task"]);init=int(src["init"]);sn=npb.SUITES[suite]
        if sn not in npb.SUITE_CACHE:npb.SUITE_CACHE[sn]=npb.BENCH[sn]()
        ts=npb.SUITE_CACHE[sn];t=ts.get_task(task);random.seed(0);np.random.seed(0)
        e=npb.OffScreenRenderEnv(bddl_file_name=os.path.join(npb.get_libero_path("bddl_files"),t.problem_folder,t.bddl_file),camera_heights=256,camera_widths=256)
        try:
            e.seed(0);e.reset();obs=e.set_init_state(ts.get_task_init_states(task)[init])
            for _ in range(10):obs,_,_,_=e.step([0.]*6+[-1.])
            assert npb.seal(e,obs)==str(a["sim_start"])
            special={}
            for n,ks in p["grasp_reference_sources"].items():
                if key not in ks:continue
                oi=a["objects"].tolist().index(n);gr=a["grasp"][:,oi];up=np.flatnonzero(gr&(a["rise"][:,oi]>=.025));assert len(up)
                ix=int(up[0])
                while ix>0 and gr[ix-1]:ix-=1
                special.setdefault(ix,[]).append((n,oi))
            items=npb.free_objects(e.env);acts=src["actions"]
            for ix in range(max(special)+1):
                if ix in special:
                    _,q,_=npb.pack(obs);assert np.array_equal(q,a["q"][ix])
                    for n,oi in special[ix]:
                        pose=np.array(e.env.sim.data.get_joint_qpos(items[n][0]),copy=True)
                        assert e.env._check_grasp(e.env.robots[0].gripper,e.env.objects_dict[n])
                        rot=Rotation.from_quat(pose[[4,5,6,3]])
                        loc=rot.inv().apply(q[:3]-pose[:3])
                        entries.append(dict(object=n,src=key,t=ix,offset=loc.tolist()));offsets.setdefault(n,[]).append(loc)
                if ix<max(special):obs,_,_,_=e.step(acts[ix].astype(np.float64).tolist())
        finally:e.close();a.close();src.close()
    v=dict(references=entries,offsets={n:np.median(vals,axis=0).tolist() for n,vals in offsets.items()})
    assert set(v["offsets"])==set(p["grasp_reference_sources"])
    tmp=R/"reference.part";tmp.write_text(json.dumps(v,indent=2)+"\n");tmp.replace(R/"reference.json")
    print("calibrated",len(v["offsets"]),"objects",len(entries),"true grasp events",flush=True)

if __name__=="__main__":run()
