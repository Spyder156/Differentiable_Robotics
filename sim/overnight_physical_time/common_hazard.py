"""Use the same conditional uniform variates for learned and source-duration clocks."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json,os,sys,time
import numpy as np
import torch
from joint import CANDIDATES
from paths import PhysicalActor
from protocol_time import sha
from native import Camera,observe_trial,atomic_json
from native_joint import store,uniform
from native_time import TimedControl

MODES=('physical_turn','emitted_turn')
def conditional(durations):
    d=np.asarray(durations,'d');assert d.shape==(5,) and np.isfinite(d).all() and np.min(d)>=0 and abs(d.sum()-1)<1e-5
    d=d/d.sum();tails=np.cumsum(d[::-1])[::-1];conditional=np.divide(d,tails,out=np.ones_like(d),where=tails>0).clip(0,1)
    result=conditional*np.r_[1,np.cumprod(1-conditional[:-1])]
    assert np.max(np.abs(result-d))<1e-10
    return conditional

class ClockReadout:
    """All trained motor and memory functions are forwarded untouched."""
    def __init__(self,actor,hazards):
        self.base=actor;self.hazards=hazards;self.phase=0;self.original=[]
    def __getattr__(self,name):return getattr(self.base,name)
    def clock(self,m,bend,valid):
        self.original.append(float(self.base.clock(m,bend,valid).float().sigmoid()))
        p=float(self.hazards[CANDIDATES.index(self.phase)])
        # The last candidate is forced under the original clock regardless of this scalar.
        logit=float(np.log(p)-np.log1p(-p)) if 0<p<1 else 90. if p==1 else -90.
        return torch.tensor([logit],device=m.device,dtype=torch.float32)

class CommonHazard(TimedControl):
    def __init__(self,actor,language,case,rule,source_duration):
        super().__init__(actor,language,case,rule,source_duration)
        self.actor=ClockReadout(actor,conditional(source_duration))
    def step(self,z,q,t):
        self.actor.phase=t%12
        return super().step(z,q,t)
    def measurements(self):
        d=super().measurements();assert len(self.actor.original)==len(d['boundary_ticks'])
        d['retained_hypothetical_learned_hazard']=np.array(self.actor.original,dtype='f')
        return d

def register(base):
    dest=base/'common_hazards';dest.mkdir(exist_ok=True)
    for n in ['locks','native','logs']: (dest/n).mkdir(exist_ok=True)
    parent=json.loads((base/'protocol.json').read_text())
    spec=dict(design='Secondary same-motor allocation control. The 80×3 seed 11 primary cohort had been partially inspected, including 38 physical-turn successes versus 36 independent native duration draw. Unchanged primary estimates remain separately reported. For each of the same trained physical-turn and emitted-turn actors derive conditional phase hazards from its source-only validated duration law d_j. Every eligible native decision uses its original hashed case/block/phase uniform. Candidate eligibility, forced final launch, native sensor, motor, language, precision, decoder, start and budget all remain shared. Three seeds and all 80 pre-existing physical starts per arm. No threshold tuning or target-derived duration histogram. Score all rows regardless of whether the two clocks ever disagree. Verify exact common-prefix action/observation equality and report any mismatch.',
       modes=MODES,seeds=parent['seeds'],cases=parent['cases'],control_rows=480,source_duration_reconstruction='h_j=d_j/sum(d_j through d_last). The chronological product of survival and h reconstructs the same five-way duration distribution.',
       parent=sha(base/'protocol.json'),runtime={k:sha(base/'code'/k) for k in ('common_hazard.py','paths.py','native_time.py')},native_reference=sha(base/'legacy/code/native_joint.py'))
    p=dest/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(spec))
    else:atomic_json(p,spec)
    for mode in MODES:
        for seed in spec['seeds']:
            slug=f'{mode}_{seed}';receipt=base/'locks'/(slug+'.json');target=dest/'locks'/(slug+'.json')
            if not receipt.exists() or target.exists():continue
            model=base/'models'/(slug+'.pt');d=json.loads(receipt.read_text());assert sha(model)==d['weight']
            state=torch.load(model,map_location='cpu',weights_only=True);weights=state['selected']['duration_weights'];hazards=conditional(weights)
            atomic_json(target,dict(parent_weight=d['weight'],source_fit_receipt=sha(receipt),protocol=sha(p),source_validation_dist=weights,
                                    source_phase_hazards=hazards.tolist(),source_validation_windows=state['selected']['n'],hash_source='allocation/suite/task/init/macroblock/phase, first uint64 little-endian divided by 2^64, exactly as the original actor.'))
    if len(list((dest/'locks').glob('*.json')))==6:(dest/'locked').touch()

@torch.inference_mode()
def execute(base,lane):
    from sim_client import Sim
    torch.set_num_threads(2);root=base/'common_hazards';spec=json.loads((root/'protocol.json').read_text());width=8
    camera=Camera(base/'inputs',Path(os.environ['INERTIA_V1C']));pool=ThreadPoolExecutor(width)
    env=list(pool.map(lambda i:Sim(port=25800+lane*12+i,server=str(base/'inputs/server.py'),log=str(root/'logs'/f'sim_{lane}_{i}.log')),range(width)))
    try:
        for seed in spec['seeds']:
            for mode in MODES:
                tag=f'{mode}_{seed}_common_hazard';folder=root/'native'/tag;folder.mkdir(exist_ok=True)
                lock=root/'locks'/f'{mode}_{seed}.json';data=json.loads(lock.read_text());pt=base/'models'/f'{mode}_{seed}.pt';assert data['parent_weight']==sha(pt) and data['protocol']==sha(root/'protocol.json')
                ck=torch.load(pt,map_location='cpu',weights_only=True);actor=PhysicalActor(mode).cuda().eval();actor.load_state_dict(ck['state'])
                jobs=[(c,folder/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}.npz") for c in spec['cases'][lane::2]];jobs=[j for j in jobs if not j[1].exists()]
                for i in range(0,len(jobs),width):
                    rows=jobs[i:i+width];obs=list(pool.map(lambda x:x[0].fresh_reset(x[1]['suite'],x[1]['task'],x[1]['init']),zip(env,[j[0] for j in rows])))
                    sessions={}
                    for j,((c,p),o) in enumerate(zip(rows,obs)):
                        gate=partial(CommonHazard,case=c,rule='dynamic',source_duration=data['source_validation_dist'])
                        sessions[j]=observe_trial(env[j],camera,actor,base,tag,c,o,sha(lock),controller=gate,weight_hash=data['parent_weight'])
                    images={j:next(g) for j,g in sessions.items()}
                    while images:
                        ids=list(images);z=camera.encode([images[k] for k in ids]);a=[sessions[k].send(v) for k,v in zip(ids,z)]
                        obs=list(pool.map(lambda x:env[x[0]].step(x[1]),zip(ids,a)))
                        for j,o in zip(ids,obs):
                            try:images[j]=sessions[j].send(o)
                            except StopIteration as finish:
                                r=finish.value;c=rows[j][0];cut=np.asarray(r['launch']);n=r['steps'];idx=np.searchsorted(cut,np.arange(n),side='right')-1
                                assert np.array_equal(r['a'],np.asarray(r['proposal'])[idx,np.arange(n)-cut[idx]]) and all(((cut>=t)&(cut<t+12)).sum()==2 for t in range(0,n-11,12))
                                for tick,u,p,start in zip(r['boundary_ticks'],r['uniform_draw'],r['hazard'],r['selected']):
                                    assert u==uniform(c,int(tick)//12,int(tick)%12)
                                    assert bool(start)==(int(tick)%12==10 or u<p)
                                r.pop('z');r.pop('memory');store(rows[j][1],r);del images[j]
                    print(tag,lane,i+len(rows),len(jobs),flush=True)
    finally:list(pool.map(lambda e:e.close(),env));pool.shutdown()
    (root/f'lane_{lane}.complete').touch()
if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='register':register(base)
    else:execute(base,int(sys.argv[2]))
