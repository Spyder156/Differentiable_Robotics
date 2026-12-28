"""Execute locked policies with identical motor noise and preserve each issued action sequence."""
import argparse,hashlib,json,time as clock
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import torch
from mixer import Mixer,MODES,LAGS
from dataset import inputs,partition
from records import load_camera,external,perturbation,plan,Sim,op,emit,seed_at,digest

CONTROLS=('fixed6','full10','geo_flow','blind')
METHODS=('fixed6','prefix_direct','prefix_turn','causal_direct','causal_turn','full10','geo_flow','blind',
         'physical_turn','physical_direct','retrieval_turn','retrieval_direct','predictive_surprise','arc_turn','arc_direct','prefix_stopgrad','prefix_shuffle')

class Rules:
    def __init__(self,root,mode,model_factory=Mixer,storage='fp16'):
        self.mode=mode;self.models=[];self.storage=storage
        if mode not in MODES:return
        lock=json.loads((root/'fit.lock.json').read_text())
        path=root/'models';self.stats=dict(np.load(path/'statistics.npz'))
        for seed in lock['seeds']:
            f=path/f'{mode}_s{seed}.pt'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==lock['sha256'][f.name]
            p=torch.load(f,map_location='cpu',weights_only=True)
            model=model_factory(mode).eval();model.load_state_dict(p['state'])
            self.models.append((model.cuda(),p['threshold']))
    @torch.inference_mode()
    def decide(self,cam,frames,robot,actions,p,language,t,rate):
        begin=clock.perf_counter()
        ix=np.maximum(0,t+np.array(LAGS))
        # Compute only image features for already-observed frames selected by the mixer.
        z=cam.encode([frames[j] for j in ix])
        if self.storage=='fp16':z=z.astype('float16').astype('f')
        # The common builder indexes timestamps in the native sequence.
        v,qp,time,goal,held=inputs(np.zeros((t+1,1),'f'),robot,actions,language,p,t,rate,
                                  dict(self.stats,zmu=np.zeros(1),zsd=np.ones(1)))
        v=(z-self.stats['zmu'])/self.stats['zsd']
        x=[torch.from_numpy(np.asarray(arr,'f')[None]).cuda() for arr in (v,qp,time,goal,held)]
        prep=clock.perf_counter()-begin;scoring=0.;diagnostics=0.
        scores=[];turns=[];pool=[];revision=[];attn=None
        for i,(model,threshold) in enumerate(self.models):
            before=clock.perf_counter();score,turn,_,_,_=model(*x)
            scores.append(float(score)-threshold);turns.append(float(turn))
            scoring+=clock.perf_counter()-before
            if i:continue
            before=clock.perf_counter()
            h,path,weights=model.encode(*x,return_attention=model.cfg.patches)
            prior=model.encode(*(j[:,:-1] for j in x[:3]),*x[3:])[1]
            revision.append(float((path[:,-2]-prior[:,-1]).square().mean().sqrt()))
            # Preserve three full-dimensional states for offline reconstruction of the measured bend.
            pool=path[0,-3:].cpu().numpy().astype('float16')
            if weights is not None:attn=weights[0,-1].reshape(len(LAGS),16).cpu().numpy().astype('float16')
            diagnostics+=clock.perf_counter()-before
        return bool(np.mean(scores)>0),scores,turns,pool,revision[0],attn,(prep,scoring,diagnostics)

def execute(root,c,mode,sim,conn,cam,rule,group='rollout',schedule=None):
    path=root/group/mode/(c['id']+'.npz')
    if path.exists():return
    obs=sim.fresh_reset(c['suite'],c['task'],c['init'])
    assert obs['task'].lower().strip()==c['instruction'].lower().strip()
    start=sim.fingerprint();first=digest(obs)
    initial_sensors=[hashlib.sha256(np.ascontiguousarray(obs[k]).tobytes()).hexdigest() for k in ('img','wrist','state')]
    rate=op(sim,'control_frequency')
    lang=cam.words[cam.ids[cam.clean(obs['task'])]]
    cut=[];plans=[];original=[];actions=[];frames=[];film=[];wrist=[];frame_times=[];robot=[]
    checks=[];scores=[];turns=[];state=[];revision=[];attention=[];target=[];cost=[];timing_cost=[];span=6
    start_loop=clock.perf_counter()
    for t in range(obs['max_steps']):
        external(c,sim,t);img=obs['img'][::2,::2].copy();frames.append(img);robot.append(obs['state'].copy())
        if t%4==0:
            film.append(img);wrist.append(obs['wrist'][::2,::2].copy());frame_times.append(t)
        if c['suite'] in ('object','spatial'):target.append(op(sim,'read_target')['position'])
        phase=t%12
        if mode in MODES and phase==2:
            early,s,b,z,rev,att,elapsed=rule.decide(cam,frames,robot,actions,plans[-1],lang,t,rate)
            span=2 if early else 10
            timing_cost.append(elapsed);checks.append(t);scores.append(s);turns.append(b);state.append(z);revision.append(rev)
            if att is not None:attention.append(att)
        query=(t%10==0) if mode=='full10' else (phase==0 or phase==span)
        if query:
            before=clock.perf_counter()
            out=plan(conn,obs,c,len(cut));cost.append(clock.perf_counter()-before)
            cut.append(t);plans.append(out['plan']);original.append(out['k'])
            if phase==0:
                if mode=='blind':span=[2,10][seed_at(c,t,'blind-clock')%2]
                elif mode=='geo_flow':span=int(np.clip(out['k'],2,10))
                elif mode=='fixed_early':span=2
                elif mode=='fixed_late':span=10
                elif mode=='yoked_turn':span=schedule[(t//12)%len(schedule)]
                else:span=6
        u=plans[-1][t-cut[-1]].copy();actions.append(u);obs.update(sim.step(u))
        if obs['done']:break
    loop_seconds=clock.perf_counter()-start_loop
    n=len(actions);film.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());frame_times.append(n)
    hist=op(sim,'finished_components');ended=np.asarray(hist['history'])
    assert len(ended)==n+1 and bool(ended[-1].all())==bool(obs['success'])
    idx=np.searchsorted(cut,np.arange(n),side='right')-1
    assert np.array_equal(actions,np.stack(plans)[idx,np.arange(n)-np.array(cut)[idx]])
    if mode!='full10':
        for start_t in range(0,n-11,12):assert sum(start_t<=t<start_t+12 for t in cut)==2
    emit(path,**c,method=mode,initial=start,first_digest=first,initial_sensors=initial_sensors,replayed_duration=(schedule or []),rate=rate,horizon=obs['max_steps'],steps=n,
        success=bool(obs['success']),history=ended,clauses=json.dumps(hist['labels']),cuts=cut,plans=plans,geo_native=original,
        action=actions,robot=robot,query_seconds=cost,clock_seconds=timing_cost,loop_seconds=loop_seconds,decision_ticks=checks,margin=scores,turn=turns,enriched=state,
        previous_token_revision=revision,patch_attention=attention,target_xyz=target,frame_times=frame_times,rgb=film,wrist=wrist)
    print(mode,c['id'],n,int(obs['success']),flush=True)

def run(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    cases=partition(a.root)['test']
    cam=load_camera(a.root)
    sim=Sim(port=23621+a.shard,server=str(a.root/'code/server.py'),log=str(a.root/f'rollout_sim_{a.shard}.log'))
    names=CONTROLS if a.phase=='controls' else [m for m in METHODS if m not in CONTROLS]
    if a.phase=='all':names=METHODS
    try:
        with Client(a.socket,family='AF_UNIX') as conn:
            for m in names:
                folder=a.root/'rollout'/m;folder.mkdir(exist_ok=True,parents=True)
                rule=Rules(a.root,m)
                for c in cases[a.shard::a.shards]:execute(a.root,c,m,sim,conn,cam,rule)
                del rule;torch.cuda.empty_cache()
            conn.send(None)
    finally:sim.close()
    (a.root/f'{a.phase}_rollout_{a.shard}.complete').write_text('All scheduled cases finished.\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('socket');p.add_argument('phase',choices=['controls','learned','all'])
    p.add_argument('shard',type=int);p.add_argument('shards',type=int);run(p.parse_args())
