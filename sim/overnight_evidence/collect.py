"""Collect synchronized dual-camera observations and private named acquisition labels in native LIBERO."""
import argparse,hashlib,json,math,os,random,sys,time
from pathlib import Path
import numpy as np

R=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"))
sys.path.insert(0,"/workspace/sim/LIBERO")
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
BENCH=benchmark.get_benchmark_dict();SUITES={"10":"libero_10","object":"libero_object","goal":"libero_goal","spatial":"libero_spatial"}
CACHE={}

def digest(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def pack(o):
    quat=np.asarray(o["robot0_eef_quat"]).copy();quat[3]=np.clip(quat[3],-1,1);s=np.sqrt(max(0,1-quat[3]**2))
    rot=(quat[:3]*(2*np.arccos(quat[3])/s)) if s>1e-8 else np.zeros(3)
    q=np.r_[o["robot0_eef_pos"],rot,o["robot0_gripper_qpos"]].astype(np.float32)
    return np.ascontiguousarray(o["agentview_image"][::-1,::-1]),np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1,::-1]),q

def get_env(suite,task,init):
    suite=SUITES[suite]
    if suite not in CACHE:CACHE[suite]=BENCH[suite]()
    group=CACHE[suite];spec=group.get_task(task);random.seed(0);np.random.seed(0)
    e=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"),spec.problem_folder,spec.bddl_file),camera_heights=128,camera_widths=128)
    e.seed(0);e.reset();o=e.set_init_state(group.get_task_init_states(task)[init]);return e,o,spec.language

class Physical:
    def __init__(self,e,target):
        self.e=e;self.env=e.env;self.sim=self.env.sim;self.m=self.sim.model;self.d=self.sim.data;self.target=target
        self.names=[];self.joints=[]
        for n,obj in sorted(self.env.objects_dict.items()):
            if len(obj.joints)==1 and np.shape(self.d.get_joint_qpos(obj.joints[0]))==(7,):
                self.names.append(n);self.joints.append(obj.joints[0])
        self.index=self.names.index(target);self.joint=self.joints[self.index];self.goal=self.env.parsed_problem["goal_state"]
        self.gripper=self.env.robots[0].gripper;gg=self.gripper.important_geoms
        self.fingers=[{self.m.geom_name2id(n) for n in gg[k+"_finger"]+gg[k+"_fingerpad"]} for k in ("left","right")]
        self.pads=[{self.m.geom_name2id(n) for n in gg[k+"_fingerpad"]} for k in ("left","right")]
        self.collision={self.m.geom_name2id(g):i for i,n in enumerate(self.names) for g in self.env.objects_dict[n].contact_geoms}
        affected=self.fingers[0]|self.fingers[1]|{g for g,i in self.collision.items() if i==self.index}
        self.friction_ids=np.array(sorted(affected),int);self.friction=self.m.geom_friction[self.friction_ids].copy()
        self.body=self.m.body_name2id(self.env.objects_dict[target].root_body);self.mass=self.m.body_mass[self.body]
        self.z0=self.positions()[:,2].copy()
    def positions(self):
        return np.asarray([self.d.get_joint_qpos(j)[:3].copy() for j in self.joints])
    def settle(self,vec):
        q=self.d.get_joint_qpos(self.joint).copy();q[:2]+=vec;self.d.set_joint_qpos(self.joint,q);self.sim.forward()
        for _ in range(10):o,_,_,_=self.e.step([0.]*6+[-1.])
        self.z0=self.positions()[:,2].copy();return o
    def force(self,row,t,c):
        mode=row["mode"];self.m.geom_friction[self.friction_ids]=self.friction;self.d.xfrc_applied[self.body]=0.
        active=(max(0,c["close"]-1)<=t<c["decision"]+3) if mode=="slick" else (c["grasp"]+3<=t<c["decision"]+3 and mode=="slip")
        if active:self.m.geom_friction[self.friction_ids]=np.array([.006,.0001,.00005])
        if mode=="slip" and c["grasp"]+3<=t<c["grasp"]+8:
            angle=row["seed"]%360*np.pi/180;self.d.xfrc_applied[self.body,:2]=self.mass*43*np.array([np.cos(angle),np.sin(angle)])
    def read(self,t):
        pos=self.positions();touch=np.zeros((len(self.names),2),bool);pads=np.zeros_like(touch)
        for c in self.d.contact[:self.d.ncon]:
            for g,ob in ((int(c.geom1),int(c.geom2)),(int(c.geom2),int(c.geom1))):
                ix=self.collision.get(ob)
                if ix is None:continue
                for s in (0,1):
                    if g in self.fingers[s]:touch[ix,s]=True
                    if g in self.pads[s]:pads[ix,s]=True
        grasp=pads.all(1)
        if t%37==0:assert all(bool(self.env._check_grasp(self.gripper,self.env.objects_dict[n]))==bool(grasp[i]) for i,n in enumerate(self.names))
        return pos,touch,grasp,np.asarray([self.env._eval_predicate(z) for z in self.goal],bool)

def shift(row):
    rng=np.random.RandomState(row["seed"]);a=rng.uniform(0,2*np.pi);e=np.array([np.cos(a),np.sin(a)])
    if row["mode"]=="offset_near":return e*rng.uniform(.012,.023)
    if row["mode"]=="offset_far":return -e*rng.uniform(.036,.060)
    return np.zeros(2)

def run(row,source,dest,force_full=False):
    c=source["targets"][row["target_idx"]]
    with np.load(R/"sources"/(row["case"]+".npz")) as f:ac=f["action"]
    e,o,language=get_env(source["suite"],source["task"],row["init"])
    try:
        phy=Physical(e,c["object"]);vec=shift(row);o=phy.settle(vec);start0=pack(o)
        start=digest(e.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl,*start0)
        begin=max(0,c["grasp"]-36);end=min(len(ac),max(c["up"]+40,c["grasp"]+50))
        if force_full:end=len(ac)
        frames=[];wrist=[];qs=[];ps=[];touch=[];gr=[];cl=[];ticks=[];done=False
        for t in range(end+1):
            if t>=begin:
                im,wr,q=pack(o);pos,ct,g,clauses=phy.read(t)
                frames.append(im);wrist.append(wr);qs.append(q);ps.append(pos);touch.append(ct);gr.append(g);cl.append(clauses);ticks.append(t)
            if t==end or done:break
            phy.force(row,t,c);o,_,done,_=e.step(ac[t].astype(float).tolist())
        if not ticks:raise ValueError(("terminated before reference window",row))
        end=ticks[-1];tmp=dest.with_suffix(".part");dest.parent.mkdir(parents=True,exist_ok=True)
        with tmp.open("wb") as f:
            np.savez_compressed(f,rgb=frames,wrist=wrist,q=qs,actions=ac[begin:end],previous=ac[begin-1] if begin else np.zeros(7,np.float32),ticks=ticks,
                language=language,ref_close=c["close"],ref_grasp=c["grasp"],ref_lift=c["up"],decision=c["decision"],start=start,
                command_hash=digest(ac[:end]),at_start=digest(*start0),src_key=source["key"],**row,
                truth_positions=np.asarray(ps,np.float32),truth_z0=phy.z0.astype(np.float32),truth_touch=touch,truth_grasp=gr,
                truth_clauses=cl,truth_clause_names=json.dumps(phy.goal),truth_objects=np.array(phy.names),truth_target=phy.index,truth_xy_shift=vec,truth_terminal=done)
        tmp.replace(dest)
        return len(ticks)
    finally:e.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);p.add_argument("--pilot",action="store_true");p.add_argument("--only");a=p.parse_args()
    proto=json.loads((R/"protocol.json").read_text());source={s["key"]:s for s in proto["sources"]}
    rows=[json.loads(s) for s in (R/"manifest.jsonl").read_text().splitlines()]
    if a.pilot:
        rows=[r for r in rows if r["split"]=="train" and r["init"]==6 and r["task_name"] in ("10_4","object_6","spatial_7","10_2") and r["target_idx"]==0]
    if a.only:rows=[r for r in rows if r["split"]==a.only]
    # Deterministic sharding by group keeps both cameras and all intervention arms of a pair on the same device.
    chosen=[r for r in rows if int(hashlib.sha256(r["group"].encode()).hexdigest()[:8],16)%a.shards==a.shard]
    chosen.sort(key=lambda r:hashlib.sha256(r['group'].encode()).hexdigest()+r["mode"])
    for n,row in enumerate(chosen):
        dest=R/("pilot" if a.pilot else "data")/row["split"]/(row["id"]+".npz")
        if not dest.exists():
            t=time.time();sz=run(row,source[row["case"]],dest)
            print(row["id"],sz,round(time.time()-t,2),n+1,len(chosen),flush=True)
    print("COMPLETE",a.shard,len(chosen),flush=True)
if __name__=="__main__":main()
