"""Read-only native MuJoCo instrumentation and owned action-replay executor (Python 3.8)."""
import hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
import mujoco
ROOT=Path(sys.argv[1])
base=(ROOT/"sim_server.py").read_text()
assert base.count("bench = benchmark.get_benchmark_dict()")==1
exec(compile(base[:base.index("bench = benchmark.get_benchmark_dict()")],"canonical_native_definitions","exec"))
BENCH=benchmark.get_benchmark_dict(); SUITE_CACHE={}


def digest(*arrays):
    hh=hashlib.sha256()
    for arr in arrays:hh.update(np.ascontiguousarray(arr).tobytes())
    return hh.hexdigest()


def pack(obs):
    return obs_pack(obs)


def seal(env,obs):
    im,q,_=pack(obs);r=env.robots[0]
    return digest(env.get_sim_state(),env.sim.data.qacc_warmstart,env.sim.data.ctrl,r.gripper.current_action,r.controller.goal_pos,r.controller.goal_ori,im,q)


class Recorder:
    def __init__(self,env):
        self.env=env;native=env.env;self.native=native
        self.sim=native.sim;self.m=self.sim.model;self.d=self.sim.data
        self.raw=self.m._model;self.dat=self.d._data
        items=free_objects(native);self.names=sorted(items);self.joints=[items[n][0] for n in self.names]
        self.z0=np.array([items[n][1][2] for n in self.names])
        self.native_goals=native.parsed_problem["goal_state"]
        self.terms=[self.names.index(v[1]) for v in self.native_goals if v[0] in ("in","on") and v[1] in self.names]
        self.terms=sorted(set(self.terms))
        receiver=[str(v[2]) for v in self.native_goals if len(v)>2]
        self.receivers=[i for i,n in enumerate(self.names) if any(v==n or v.startswith(n+"_") for v in receiver)]
        gg=native.robots[0].gripper.important_geoms
        self.fingers=[{self.m.geom_name2id(n) for n in gg[side+"_finger"]+gg[side+"_fingerpad"]} for side in ("left","right")]
        self.pads=[[self.m.geom_name2id(n) for n in gg[s+"_fingerpad"]] for s in ("left","right")]
        self.geoms=[np.array([self.m.geom_name2id(x) for x in native.objects_dict[n].contact_geoms],int) for n in self.names]
        self.owner={g:i for i,gs in enumerate(self.geoms) for g in gs}
        self.fixture={}
        for group in (getattr(native,"fixtures_dict",{}),getattr(native,"objects_dict",{})):
            for name,obj in group.items():
                if name in self.names:continue
                for geom in getattr(obj,"contact_geoms",[]):self.fixture[self.m.geom_name2id(geom)]=name
        self.fixed_names=sorted(set(self.fixture.values()));self.fixed_ids={k:i for i,k in enumerate(self.fixed_names)}
        self.box=np.asarray(self.m.geom_rbound)
        self.data={k:[] for k in ("pad","center","pos","rise","finger","grasp","fixed_finger","clauses")}

    def record(self,q):
        contacts=np.zeros((len(self.names),2),bool);pad_contact=np.zeros_like(contacts)
        fixture=np.zeros((len(self.fixed_names),2),bool)
        for c in self.d.contact[:self.d.ncon]:
            for g,o in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                for side in (0,1):
                    if g not in self.fingers[side]:continue
                    if o in self.owner:
                        i=self.owner[o];contacts[i,side]=True
                        if g in self.pads[side]:pad_contact[i,side]=True
                    elif o in self.fixture:fixture[self.fixed_ids[self.fixture[o]],side]=True
        grasp=pad_contact.all(1)
        tick=len(self.data["rise"])
        if tick<3 or tick%97==0:
            official=[self.native._check_grasp(self.native.robots[0].gripper,self.native.objects_dict[n]) for n in self.names]
            assert np.array_equal(official,grasp),("native grasp disagrees",self.names,official,grasp)
        pos=np.array([self.d.get_joint_qpos(j)[:3] for j in self.joints]);rise=pos[:,2]-self.z0
        center=np.linalg.norm(pos-q[None,:3],axis=1)
        distance=np.full((len(self.terms),2),.25)
        for ai,idx in enumerate(self.terms):
            gs=self.geoms[idx]
            for side,pads in enumerate(self.pads):
                best=.25
                for pid in pads:
                    bound=np.linalg.norm(self.d.geom_xpos[gs]-self.d.geom_xpos[pid],axis=1)-self.box[gs]-self.box[pid]
                    for j in np.argsort(bound):
                        if bound[j]>=best:break
                        v=mujoco.mj_geomDistance(self.raw,self.dat,int(pid),int(gs[j]),.25,None)
                        if v<best:best=float(v)
                distance[ai,side]=best
        for k,x in (("pad",distance),("center",center),("pos",pos),("rise",rise),("finger",contacts),("grasp",grasp),("fixed_finger",fixture),
                    ("clauses",[self.native._eval_predicate(c) for c in self.native_goals])):
            self.data[k].append(np.asarray(x))


def replay(src,key,variant):
    output=ROOT/"result"/(key+"__"+variant+".npz")
    if output.exists():return
    begin=time.monotonic();f=np.load(src,allow_pickle=False)
    suite,task,init,arm=str(f["suite"]),int(f["task"]),int(f["init"]),str(f["arm"])
    suite_name=SUITES[suite]
    if suite_name not in SUITE_CACHE:SUITE_CACHE[suite_name]=BENCH[suite_name]()
    ts=SUITE_CACHE[suite_name];task_obj=ts.get_task(task)
    random.seed(0);np.random.seed(0)
    env=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"),task_obj.problem_folder,task_obj.bddl_file),camera_heights=256,camera_widths=256)
    try:
        env.seed(0);env.reset();states=ts.get_task_init_states(task)
        obs=env.set_init_state(states[init%len(states)])
        for _ in range(10):obs,_,_,_=env.step([0.0]*6+[-1.0])
        first=seal(env,obs);im,initial_q,wrist=pack(obs);camera=digest(im,wrist,initial_q) if arm=="pi05" else digest(im,initial_q)
        rec=Recorder(env);actions=f["actions"].copy();T=len(actions);override=-1
        normal=ROOT/"result"/(key+"__normal.npz")
        if variant!="normal":
            with np.load(normal) as orig:
                # min over target subjects of max(left,right), left+right both near the same object.
                pad=orig["pad"][:-1];assert pad.shape[1]>0
                distances=np.max(pad,axis=2).min(1)
                nearest=int(np.argmin(distances))
            override=max(0,min(T-16,nearest-2)) if variant=="proximity" else max(0,min(T-16,T//2))
            actions[override:override+16,6]=1.
        expected=f["states"];ft={int(t):str(v) for t,v in zip(f["ticks"],f["frames"])}
        checked=[];cams=[];qlog=[];tip=[];done=False
        for t in range(T+1):
            img,q,w=pack(obs);rec.record(q);tip.append(q)
            if t in ft:cams.append((t,digest(img[::2,::2])==ft[t]))
            if t==T or done:break
            checked.append(float(np.max(np.abs(q-expected[t]))));qlog.append(q)
            obs,_,done,_=env.step(np.asarray(actions[t],dtype=np.float64).tolist())
        result={k:np.asarray(v,dtype=np.float32) if k in ("pad","center","pos","rise") else np.asarray(v,dtype=bool) for k,v in rec.data.items()}
        if len(rec.terms):
            # Signed distance must be near zero at native pad contacts on this exact object.
            for j,idx in enumerate(rec.terms):
                hit=result["grasp"][:,idx]
                if hit.any():assert np.max(result["pad"][hit,j])<.01,("contact distances",result["pad"][hit,j].max())
        cn=np.array(cams);baseline=variant=="normal";glog=result["clauses"]
        parity=dict(start=first==str(f["start"]),initial_camera=camera==str(f["camera"]),states=len(checked)==len(expected) and max(checked,default=0)==0,
                    initial_state=bool(np.array_equal(tip[0],expected[0])),camera_all=bool(cn[:,1].all() and len(cams)==len(ft)),terminal_camera=bool(cams[-1]==(T,True)),
                    command_digest=digest(actions[:len(qlog)]),source_command_digest=digest(f["actions"]),arm_digest=digest(actions[:,:6]),source_arm_digest=digest(f["actions"][:,:6]),
                    state_max_abs=max(checked,default=0),terminal_goal=bool(done)==bool(f["success"]),duration=len(qlog)==T,
                    goal_history=bool(np.array_equal(glog,f["clauses"])) if "clauses" in f.files else None)
        tmp=output.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,**result,goal=bool(done),q=np.asarray(tip),actions=actions[:len(qlog)],objects=np.asarray(rec.names),
                   terminals=np.asarray(rec.terms,dtype=int),receivers=np.asarray(rec.receivers,dtype=int),fixtures=np.asarray(rec.fixed_names),goals=json.dumps(rec.native_goals),
                   suite=suite,task=task,init=init,arm=arm,variant=variant,intervention=override,parity=json.dumps(parity),sim_start=first,camera=camera,expected=int(f["success"]))
        tmp.replace(output)
        print(key,variant,len(qlog),int(done),parity["start"],parity["states"],round(time.monotonic()-begin,2),flush=True)
    finally:env.close();f.close()


if __name__=="__main__":
    inputs=ROOT/"inputs";(ROOT/"result").mkdir(exist_ok=True)
    mode=sys.argv[2] if len(sys.argv)>2 else "full"
    if mode=="smoke":
        chosen=[inputs/"act_object_7_18_11_clean_full_geometry.npz",inputs/"pi05_t00_i14_fixed8.npz"]
        for src in chosen:replay(src,src.stem,"normal")
    else:
        for src in sorted(inputs.glob("*.npz")):
            replay(src,src.stem,"normal")
        for src in sorted(inputs.glob("*.npz")):
            with np.load(src) as z:apply=bool(z["pulses"])
            if apply:
                for variant in ("proximity","midpoint"):replay(src,src.stem,variant)
        (ROOT/"COMPLETE").write_text(str(time.time()))
