"""Evaluate a genuinely free-running action policy and enforce each scheduled routing decision."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json,os,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from native import Camera,Controller,observe_trial
from native_joint import uniform,store
from protocol import sha
from joint import JointActor,SEEDS
from renewal import MIN_AGE,MAX_AGE,NAMES

class RenewalControl(Controller):
    def __init__(self,actor,language,case,rule,selected):
        super().__init__(actor,language);self.case=case;self.rule=rule;self.offset=selected['offset']
        self.distribution=np.cumsum(selected['durations']);self.tick_log=[];self.bends=[];self.hazards=[];self.cut_log=[];self.draws=[];self.total=0.
    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t))
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            mem,path=self.actor.observe(*self.batch());score,bend=self.actor.hazard(mem,path)
            theta=float(bend);self.total+=theta
            if self.rule=='integral':score=self.actor.cut_bias+F.softplus(self.actor.cut_gain)*(self.total-2.)
            prob=float((score.float()+self.offset).sigmoid());u=uniform(self.case,t,0)
            if t==0:cut=True
            elif self.rule=='fixed':cut=self.age==6
            elif self.rule=='duration_draw':cut=self.age==self.goal_age
            else:cut=self.age>=MAX_AGE or (self.age>=MIN_AGE and u<prob)
            if t and self.age>=MIN_AGE:
                self.tick_log.append(t);self.bends.append(theta);self.hazards.append(prob);self.cut_log.append(cut);self.draws.append(u)
            if cut:
                output=self.actor.plan(mem)[0].float();self.plan=self.actor.native(output)[0].cpu().numpy()
                self.age=0;self.total=0.
                if self.rule=='duration_draw':
                    self.goal_age=int(np.clip(1+np.searchsorted(self.distribution,uniform(self.case,t,-1)),MIN_AGE,MAX_AGE))
        cmd=self.plan[self.age].copy();self.age+=1;self.previous=cmd
        return cmd,(mem if cut else None)
    def measurements(self):
        return dict(boundary_ticks=self.tick_log,turn=self.bends,boundary_hazard=self.hazards,selected=self.cut_log,uniform_draw=self.draws)

@torch.inference_mode()
def main(root,width):
    sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    spec=json.loads((root/'renewal_protocol.json').read_text());torch.set_num_threads(2)
    cam=Camera(root/'inputs',Path(os.environ['INERTIA_V1C']))
    pool=ThreadPoolExecutor(width)
    envs=list(pool.map(lambda i:Sim(port=25480+i,server=str(root/'inputs/server.py'),log=str(root/'logs'/f'free_sim_{i}.log')),range(width)))
    try:
        for seed in SEEDS:
            for rule in NAMES:
                base=f'{rule}_{seed}';lock=root/'renewal_models'/(base+'.json');weight=lock.with_suffix('.pt')
                while not lock.exists():time.sleep(15)
                receipt=json.loads(lock.read_text());digest=sha(weight)
                assert digest==receipt['weight'] and receipt['protocol']==sha(root/'renewal_protocol.json')
                state=torch.load(weight,map_location='cpu',weights_only=True)
                net=JointActor('direct' if rule=='direct' else 'turn').cuda().eval();net.load_state_dict(state['state'])
                for mode in ([rule,'duration_draw'] if rule=='turn' else [rule]):
                    tag=base+'_'+mode;folder=root/'renewal_native'/tag;folder.mkdir(parents=True,exist_ok=True)
                    jobs=[(c,folder/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz") for c in spec['cases']]
                    jobs=[j for j in jobs if not j[1].exists()]
                    for first in range(0,len(jobs),width):
                        batch=jobs[first:first+width]
                        resets=list(pool.map(lambda x:x[0].fresh_reset(x[1]['suite'],x[1]['task'],x[1]['init']),zip(envs,[c for c,_ in batch])))
                        sessions={}
                        for i,((c,_),o) in enumerate(zip(batch,resets)):
                            control=partial(RenewalControl,case=c,rule=mode,selected=state['selected'])
                            sessions[i]=observe_trial(envs[i],cam,net,root,tag,c,o,sha(lock),controller=control,weight_hash=digest)
                        frames={i:next(g) for i,g in sessions.items()}
                        while frames:
                            ids=list(frames);z=cam.encode([frames[i] for i in ids]);acts=[sessions[i].send(v) for i,v in zip(ids,z)]
                            next_obs=list(pool.map(lambda x:envs[x[0]].step(x[1]),zip(ids,acts)))
                            for i,o in zip(ids,next_obs):
                                try:frames[i]=sessions[i].send(o)
                                except StopIteration as end:
                                    data=end.value;cuts=np.asarray(data['launch']);n=data['steps']
                                    assert ((np.diff(cuts)>=MIN_AGE)&(np.diff(cuts)<=MAX_AGE)).all()
                                    ix=np.searchsorted(cuts,np.arange(n),side='right')-1
                                    assert np.array_equal(data['a'],np.asarray(data['proposal'])[ix,np.arange(n)-cuts[ix]])
                                    store(batch[i][1],data);del frames[i]
                                    print(tag,batch[i][1].stem,n,len(cuts),int(data['success']),flush=True)
                    (root/'locks'/(tag+'.renewal.complete')).write_text('Every registered physical trial complete.\n')
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (root/'renewal_native.complete').write_text('All free-running native evaluations complete.\n')
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
