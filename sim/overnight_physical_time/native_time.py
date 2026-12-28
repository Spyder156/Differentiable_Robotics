"""Replay all model and time-signal interventions under equal native physics and call budgets."""
import collections,hashlib,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from native import Camera,Controller,observe_trial,parity
from native_joint import JointControl,uniform,store
from joint import JointActor,CANDIDATES
from paths import PhysicalActor
from protocol_time import sha

class TimedControl(Controller):
    def __init__(self,actor,language,case,rule,source_duration):
        super().__init__(actor,language);self.icase=case;self.rule=rule;self.dist=source_duration
        self.hist=collections.deque(maxlen=10);self.out=[];self.used=False
    def push(self,z,q,t):
        sec=np.float32(t*.05)
        if self.hist and sec==self.hist[-1][3]:return
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),sec))
    def sensor(self):
        seq=list(self.hist);seq=[seq[0]]*(10-len(seq))+seq
        return tuple(torch.as_tensor(np.stack(v),device='cuda').float()[None] for v in zip(*seq))+(self.lang,)
    @torch.inference_mode()
    def step(self,z,q,t):
        self.push(z,q,t)
        ph=t%12;blk=t//12;start=ph==0;memory=None
        if start:
            self.used=False
            self.draw=CANDIDATES[min(4,np.searchsorted(np.cumsum(self.dist),uniform(self.icase,blk,-1)))]
        check=ph in CANDIDATES and not self.used
        if start or check:
            with torch.autocast('cuda',torch.bfloat16):
                x=self.sensor();m,e,pad,bend,valid=self.actor.encode(*x)
                if check and self.rule in ("emitted_clock","revised_clock"):
                    _,_,_,bend,valid=self.actor.encode(*x,clock_view="emitted" if self.rule=="emitted_clock" else "revised")
                if check:
                    p=float(self.actor.clock(m,bend,valid).sigmoid());u=uniform(self.icase,blk,ph)
                    start=(ph==6 if self.rule=='fixed' else ph==self.draw if self.rule=='duration_draw' else ph==10 or u<p)
                    self.out.append((t,float(bend),p,int(valid),u,int(start)));self.used=start
                if start:self.plan=self.actor.native(self.actor.decode(m,pad).float())[0].cpu().numpy();self.age=0;memory=m
        command=self.plan[self.age].copy();self.previous=command;self.age+=1
        return command,memory
    def measurements(self):
        a=np.array(self.out).reshape(-1,6)
        return dict(boundary_ticks=a[:,0].astype(int),turn=a[:,1],hazard=a[:,2],valid_bend=a[:,3].astype(bool),uniform_draw=a[:,4],selected=a[:,5].astype(bool))

def joblist(seed):
    jobs=[('physical_fixed','fixed'),('physical_direct','dynamic'),('physical_turn','dynamic'),('physical_turn','duration_draw'),('emitted_turn','dynamic'),('emitted_turn','duration_draw'),('elapsed_turn','dynamic'),('ordinal_seconds_turn','dynamic'),('physical_turn','fixed'),('physical_turn','emitted_clock'),('emitted_turn','revised_clock')]
    return [(m,seed,r) for m,r in jobs]

@torch.inference_mode()
def run(root,width,lane,lanes):
    sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    torch.set_num_threads(2);spec=json.loads((root/'protocol.json').read_text())
    camera=Camera(root/'inputs',Path(os.environ['INERTIA_V1C']))
    def tm(i):return Sim(port=25600+lane*12+i,server=str(root/'inputs/server.py'),log=str(root/'logs'/f'physics_{lane}_{i}.log'))
    pool=ThreadPoolExecutor(width);env=list(pool.map(tm,range(width)))
    # Every policy for a paired scene uses the same hardware and camera batch protocol.
    cases=spec['cases'][lane::lanes]
    jobs=[j for seed in spec['seeds'] for j in joblist(seed)]
    legacy=[(m,s,k) for s in spec['seeds'] for m,k in [('fixed','fixed'),('direct','direct'),('turn','turn'),('turn','duration_draw')]]
    jobs += [('legacy_'+m,s,k) for m,s,k in legacy]
    try:
        done=set()
        while len(done)<len(jobs):
            available=[j for j in jobs if j not in done and (j[0].startswith('legacy_') or (root/'locks'/f'{j[0]}_{j[1]}.json').is_file())]
            if not available:time.sleep(5);continue
            mode,seed,rule=available[0];old=mode.startswith('legacy_');base=mode.removeprefix('legacy_');tag=f'{mode}_{seed}_{rule}';dest=root/'native'/tag;dest.mkdir(exist_ok=True)
            source=root/'legacy' if old else root
            lock=source/'locks'/f'{base}_{seed}.json';pt=source/'models'/f'{base}_{seed}.pt';d=json.loads(lock.read_text())
            assert sha(pt)==d['weight'] and sha(source/'protocol.json')==d['protocol']
            ck=torch.load(pt,map_location='cpu',weights_only=True);net=(JointActor(base) if old else PhysicalActor(base)).cuda().eval();net.load_state_dict(ck['state'])
            controls=JointControl if old else TimedControl
            todo=[(c,dest/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}.npz") for c in cases];todo=[x for x in todo if not x[1].exists()]
            for i in range(0,len(todo),width):
                rows=todo[i:i+width]
                reset=list(pool.map(lambda arg:arg[0].fresh_reset(arg[1]['suite'],arg[1]['task'],arg[1]['init']),zip(env,[v[0] for v in rows])))
                sessions={}
                for j,((c,p),o) in enumerate(zip(rows,reset)):
                    ctrl=partial(controls,case=c,rule=rule,source_duration=ck['selected']['duration_weights'])
                    sessions[j]=observe_trial(env[j],camera,net,root,tag,c,o,sha(lock),controller=ctrl,weight_hash=d['weight'])
                images={j:next(g) for j,g in sessions.items()}
                while images:
                    ids=list(images);z=camera.encode([images[j] for j in ids])
                    a=[sessions[j].send(v) for j,v in zip(ids,z)]
                    obs=list(pool.map(lambda args:env[args[0]].step(args[1]),zip(ids,a)))
                    for j,o in zip(ids,obs):
                        try:images[j]=sessions[j].send(o)
                        except StopIteration as finish:
                            r=finish.value;cut=np.asarray(r['launch']);n=r['steps'];ix=np.searchsorted(cut,np.arange(n),side='right')-1
                            assert np.array_equal(r['a'],np.asarray(r['proposal'])[ix,np.arange(n)-cut[ix]])
                            assert all(((cut>=k)&(cut<k+12)).sum()==2 for k in range(0,n-11,12))
                            # Keep every motor command and launch proposal, and complete actual filmstrips; z/memory kept for independent oldest-reference replays.
                            if not (old and base=='fixed' and seed==11):r.pop('z');r.pop('memory')
                            store(rows[j][1],r);del images[j]
                print(lane,tag,i+len(rows),len(todo),flush=True)
            (root/'locks'/f'{tag}.lane{lane}.complete').touch();done.add((mode,seed,rule))
    finally:list(pool.map(lambda v:v.close(),env));pool.shutdown()
    (root/f'native_{lane}.complete').touch()

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
