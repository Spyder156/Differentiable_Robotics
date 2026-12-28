"""Execute frozen plan-conditioned actors with identical phase-index random draws."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse,hashlib,json,os,time
import numpy as np
import torch
from native import Camera,Controller,observe_trial
from native_joint import uniform,store
from joint import CANDIDATES
from context import ContextActor
from plan_register import ARMS,SEEDS,sha,save

def plan_digest(plan,age):
    return hashlib.sha256(np.ascontiguousarray(plan[age:],dtype=np.float32).tobytes()).hexdigest()

class Live(Controller):
    def __init__(self,actor,language,case,timing,source_duration):
        super().__init__(actor,language)
        self.case=case;self.timing=timing
        p=np.asarray(source_duration,dtype=float)
        self.reference_hazards=p/np.maximum(p[::-1].cumsum()[::-1],1.e-12)
        self.used=False;self.checks=[];self.ages=[];self.suffix=[];self.bends=[];self.residuals=[]
        self.independent=[];self.actual=[];self.rng=[];self.issued=[]
    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t))
        age=t%12;check=(age in CANDIDATES and not self.used)
        mem=None;launch=age==0
        if launch:self.used=False
        if launch or check:
            x=self.batch();block=x[3][:,-1]-age
            empty=torch.zeros((1,10,7),device="cuda")
            plan=empty if launch else torch.as_tensor(self.plan[None],device="cuda")
            active=torch.full_like(block,bool(check),dtype=torch.bool)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                memory,path=self.actor.observe_plan(x,plan,block,active)
                if check:
                    previous=tuple(v[:,:-1] for v in x[:-1])+(x[-1],)
                    before,_=self.actor.observe_plan(previous,plan,block,active)
                    score,turn,resid,indep,_,_=self.actor.decision(memory,path,before,self.timing=="no_alignment")
                    prob=float(score.sigmoid())
                    if self.timing=="duration":prob=float(self.reference_hazards[CANDIDATES.index(age)])
                    elif self.timing=="fixed6":prob=float(age==6)
                    u=uniform(self.case,t//12,age)
                    launch=age==10 or u<prob
                    assert self.age==age, (t,self.age)
                    self.checks.append(t);self.ages.append(age);self.suffix.append(plan_digest(self.plan,age))
                    self.bends.append(float(turn));self.residuals.append(float(resid));self.independent.append(float(indep))
                    self.actual.append(prob);self.rng.append(u);self.issued.append(launch);self.used=launch
                if launch:new=self.actor.motor(memory)
            if launch:
                self.plan=self.actor.native(new)[0].cpu().numpy();self.age=0;mem=memory
        command=self.plan[self.age].copy();self.previous=command;self.age+=1
        return command,mem
    def measurements(self):
        return dict(check_ticks=self.checks,active_age=self.ages,suffix_hash=self.suffix,turn=self.bends,
                    expected_residual=self.residuals,alignment_removed=self.independent,hazard=self.actual,uniform=self.rng,
                    selected=self.issued)

def load(root,arm,seed):
    if arm=="reference":
        weight=root.parent/"models"/f"fixed_{seed}.pt";receipt=root.parent/"locks"/f"fixed_{seed}.json"
        contents=torch.load(weight,map_location='cpu',weights_only=True);actor=ContextActor("turn",False)
        missing=actor.load_state_dict(contents["state"],strict=False);assert not missing.unexpected_keys
        p=np.array([0,0,1,0,0])
    else:
        rule,visible=ARMS[arm];receipt=root/"locks"/f"{arm}_{seed}.json";weight=root/"models"/f"{arm}_{seed}.pt"
        contents=torch.load(weight,map_location='cpu',weights_only=True);actor=ContextActor(rule,visible)
        actor.load_state_dict(contents["state"]);p=contents['selected']['duration']
    assert sha(weight)==json.loads(receipt.read_text())['weight']
    return actor.cuda().eval(),p,sha(weight),sha(receipt)

def conditions():
    for s in SEEDS:
        yield s,"reference","fixed6"
        for a in ARMS:
            yield s,a,"learned"
            yield s,a,"duration"
            if a=="visible_signed":yield s,a,"no_alignment"
    for s in SEEDS:
        for a in ARMS:yield s,a,"fixed6"

def check_trace(data):
    cut=np.asarray(data["launch"],int);p=np.asarray(data["proposal"]);actions=np.asarray(data['a'])
    ix=np.searchsorted(cut,np.arange(len(actions)),side='right')-1
    assert np.array_equal(actions,p[ix,np.arange(len(actions))-cut[ix]])
    for t in range(0,len(actions)-11,12):assert ((cut>=t)&(cut<t+12)).sum()==2
    assert data['success']==bool(np.all(data['clauses'][-1]))
    for t,age,digest in zip(data['check_ticks'],data['active_age'],data['suffix_hash']):
        idx=np.searchsorted(cut,t-age);assert cut[idx]==t-age and plan_digest(p[idx],age)==digest

def run(root,lanes):
    from sim_client import Sim
    spec=json.loads((root/"protocol.json").read_text());cam=Camera(root.parent/"inputs",Path(os.environ["INERTIA_V1C"]))
    torch.set_num_threads(2);pool=ThreadPoolExecutor(lanes)
    envs=list(pool.map(lambda i:Sim(port=25960+i,server=str(root.parent/'inputs/server.py'),
                                     log=str(root/'logs'/f'sim_{i}.log')),range(lanes)))
    try:
        for s,a,timing in conditions():
            name=f"{a}_{s}_{timing}";folder=root/"native"/name;folder.mkdir(exist_ok=True)
            actor,distribution,weight,lock=load(root,a,s)
            jobs=[(c,folder/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz") for c in spec['cases']]
            jobs=[v for v in jobs if not v[1].exists()]
            for start in range(0,len(jobs),lanes):
                batch=jobs[start:start+lanes]
                obs=list(pool.map(lambda it:it[0].fresh_reset(it[1]['suite'],it[1]['task'],it[1]['init']),zip(envs,[c for c,_ in batch])))
                sessions={}
                for i,((case,_),o) in enumerate(zip(batch,obs)):
                    builder=partial(Live,case=case,timing=timing,source_duration=distribution)
                    sessions[i]=observe_trial(envs[i],cam,actor,root,name,case,o,lock,controller=builder,weight_hash=weight)
                frames={i:next(k) for i,k in sessions.items()}
                while frames:
                    ids=list(frames);encoded=cam.encode([frames[i] for i in ids])
                    actions=[sessions[i].send(z) for i,z in zip(ids,encoded)]
                    outputs=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,actions)))
                    for i,out in zip(ids,outputs):
                        try:frames[i]=sessions[i].send(out)
                        except StopIteration as end:
                            d=end.value;check_trace(d)
                            # Full native image features at every control plus the 8-tick RGB film permit
                            # reconstruction of decisions and inspection of the actual motor trajectory.
                            d.pop("memory",None);store(batch[i][1],d);del frames[i]
                print(name,start+len(batch),"/",len(jobs),flush=True)
            save(root/'locks'/(name+'.native.json'),dict(weight=weight,protocol=sha(root/'protocol.json'),native_cases=len(list(folder.glob('*.npz')))))
            del actor
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    save(root/"native.complete.json",dict(conditions=len(list(conditions())),cases=len(spec["cases"])))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--lanes",type=int,default=8);a=p.parse_args();run(a.root,a.lanes)

