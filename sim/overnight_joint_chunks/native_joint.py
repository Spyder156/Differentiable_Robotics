"""Run the learned marginal boundary distribution in the live simulator with continuous observations."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from native import Camera,Controller,observe_trial,atomic_json
from joint import JointActor,CANDIDATES
from protocol import sha

def uniform(case,block,age):
    s=f"allocation/{case['suite']}/{case['task']}/{case['init']}/{block}/{age}"
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')/2**64

class JointControl(Controller):
    def __init__(self,actor,language,case,rule,source_duration):
        super().__init__(actor,language)
        self.case=case;self.rule=rule;self.probs=np.asarray(source_duration);self.used=False
        self.times=[];self.decisions=[];self.turns=[];self.randoms=[];self.tokens=[];self.ends=[]
    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t))
        phase=t%12;block=t//12;mem=None;launch=phase==0
        if launch:
            self.used=False
            if self.rule=='duration_draw':
                cdf=np.cumsum(self.probs);self.draw=CANDIDATES[min(4,np.searchsorted(cdf,uniform(self.case,block,-1)))]
        should_check=phase in CANDIDATES and not self.used
        memory=None
        if launch or should_check:
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                memory,path=self.actor.observe(*self.batch())
                if should_check:
                    logit,bend=self.actor.hazard(memory,path)
                    probability=float(logit.float().sigmoid())
                    u=uniform(self.case,block,phase)
                    if self.rule=='fixed':launch=phase==6
                    elif self.rule=='duration_draw':launch=phase==self.draw
                    else:launch=phase==10 or u<probability
                    self.times.append(t);self.turns.append(float(bend));self.decisions.append(probability)
                    self.randoms.append(u);self.ends.append(launch)
                    if t%12==2:self.tokens.append(path[0,-3:].half().cpu().numpy())
                    self.used=launch
                if launch:output=self.actor.plan(memory)[0].float()
            if launch:
                mem=memory;self.plan=self.actor.native(output)[0].cpu().numpy();self.age=0
        cmd=self.plan[self.age].copy();self.previous=cmd;self.age+=1
        return cmd,mem
    def measurements(self):
        return dict(boundary_ticks=self.times,boundary_hazard=self.decisions,turn=self.turns,
           uniform_draw=self.randoms,selected=self.ends,enriched_at_two=self.tokens)

def store(path,data):
    temp=path.with_suffix('.part')
    # Full frozen features are reproducible from the already retained RGB onset samples;
    # keep native values at control ticks, and every proposed command unabridged.
    with temp.open('wb') as f:np.savez_compressed(f,**data)
    temp.replace(path)

@torch.inference_mode()
def main(root,env_count):
    import os
    sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    spec=json.loads((root/'protocol.json').read_text());camera=Camera(root/'inputs',Path(os.environ['INERTIA_V1C']))
    torch.set_num_threads(2)
    pool=ThreadPoolExecutor(env_count)
    def build(i):return Sim(port=25300+i,server=str(root/'inputs/server.py'),log=str(root/'logs'/f'sim_{i}.log'))
    envs=list(pool.map(build,range(env_count)))
    try:
        for seed in spec['seeds']:
            for method in spec['methods']:
                tag=f'{method}_{seed}';lk=root/'locks'/(tag+'.json')
                while not lk.exists():time.sleep(15)
                record=json.loads(lk.read_text());weight=root/'models'/(tag+'.pt');digest=sha(weight)
                assert digest==record['weight'] and record['protocol']==sha(root/'protocol.json')
                blob=torch.load(weight,map_location='cpu',weights_only=True);actor=JointActor(method,demo_hz=spec.get('demo_hz',20.)).cuda().eval()
                actor.load_state_dict(blob['state'])
                for timing in ([method,'duration_draw'] if method in ('turn','inertial_turn') else [method]):
                    name=tag+'_'+timing;folder=root/'native'/name;folder.mkdir(exist_ok=True)
                    jobs=[(c,folder/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz") for c in spec['cases']]
                    jobs=[j for j in jobs if not j[1].exists()]
                    for first in range(0,len(jobs),env_count):
                        batch=jobs[first:first+env_count]
                        obs=list(pool.map(lambda it:it[0].fresh_reset(it[1]['suite'],it[1]['task'],it[1]['init']),zip(envs,[c for c,_ in batch])))
                        sessions={}
                        for i,((c,dest),o) in enumerate(zip(batch,obs)):
                            rule=partial(JointControl,case=c,rule=timing,source_duration=blob['selected']['duration_weights'])
                            sessions[i]=observe_trial(envs[i],camera,actor,root,name,c,o,sha(lk),controller=rule,weight_hash=digest)
                        frames={i:next(k) for i,k in sessions.items()}
                        while frames:
                            ids=list(frames);features=camera.encode([frames[i] for i in ids])
                            a=[sessions[i].send(z) for i,z in zip(ids,features)]
                            results=list(pool.map(lambda x:envs[x[0]].step(x[1]),zip(ids,a)))
                            for i,result in zip(ids,results):
                                try:frames[i]=sessions[i].send(result)
                                except StopIteration as end:
                                    data=end.value;cut=np.asarray(data['launch']);n=data['steps']
                                    for t in range(0,n-11,12):assert np.sum((cut>=t)&(cut<t+12))==2
                                    idx=np.searchsorted(cut,np.arange(n),side='right')-1
                                    assert np.array_equal(data['a'],np.asarray(data['proposal'])[idx,np.arange(n)-cut[idx]])
                                    store(batch[i][1],data);del frames[i]
                                    print(name,batch[i][1].stem,n,int(data['success']),flush=True)
                    (root/'locks'/(name+'.complete')).write_text('All physical starts completed.\n')
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (root/'native.complete').write_text('All native controls complete.\n')
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
