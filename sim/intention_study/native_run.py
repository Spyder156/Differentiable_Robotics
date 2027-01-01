"""Run the locked paired physical study, batching the identical frozen perception across engines."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from model import Policy
from native_env import ROOT,Language,NativeEnvironment,array_hash,rgb56


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def atomic_npz(p,values):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def atomic_json(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.part');tmp.write_text(json.dumps(v,sort_keys=True)+'\n');tmp.replace(p)

def weight_path(job):
    if job['study']=='direct':return ROOT/'direct'/f"{job['kind']}_{job['seed']}_{job['budget']}.pt"
    if job['study']=='return':return ROOT/job['model_path']
    if job['study']=='weight':return ROOT/job['model_path']
    return ROOT/'models'/f"{job['kind']}_{job['seed']}_{job['budget']}.pt"

def parent_bytes(actor):
    dig=hashlib.sha256()
    for k,v in sorted(actor.state_dict().items()):
        if not k.startswith('motor.'):
            dig.update(k.encode());dig.update(v.detach().cpu().contiguous().numpy().tobytes())
    return dig.hexdigest()

class Registry:
    def __init__(self):
        self.storage={};self.base=None;self.identity=None

    def get(self,job):
        pt=weight_path(job);rc=pt.with_suffix('.json');key=str(pt)
        if key not in self.storage:
            meta=json.loads(rc.read_text());sha=digest(pt);assert sha in (meta.get('weights'),meta.get('sha256'),meta.get('checkpoint_sha256'),meta.get('sha')),pt
            if job['study']=='direct':
                from direct_motor import DirectPolicy
                maker=DirectPolicy.load(pt,'cuda',kind=job['kind'],schedule=job['schedule']);state=(maker.model,)
            elif job['study']=='return':
                from return_policy import ReturnPolicy
                maker=ReturnPolicy.load(pt,'cuda');state=(maker.model,maker.issuer)
            else:
                maker=Policy.load(pt,'cuda',kind=job['kind'],schedule=job['schedule']);state=(maker.model,)
            pin=parent_bytes(maker.model.parent)
            if self.base is None:self.base=maker.model.parent;self.identity=pin
            assert self.identity==pin,'A core perception weight differs; shared-batch execution is invalid'
            self.storage[key]=(state,sha)
        state,sha=self.storage[key]
        if job['study']=='direct':
            from direct_motor import DirectPolicy
            obj=DirectPolicy(state[0],'cuda',job['schedule'])
        elif job['study']=='return':
            from return_policy import ReturnPolicy
            obj=ReturnPolicy(*state,device='cuda')
        else:obj=Policy(state[0],'cuda','fixed' if job['schedule']=='pinned' else job['schedule'])
        return obj,sha

class Episode:
    def __init__(self,job,case,env,lang,registry,obs):
        self.job=job;self.case=case;self.env=env;self.obs=obs;self.lang=lang(obs['task']);self.instruction=obs['task'];self.cap=obs['max_steps'];self.actor,self.sha=registry.get(job)
        self.t=0;self.prev=np.zeros(7,np.float32);self.initial=env.signature();self.start=time.monotonic();self.reference=None;self.override=job.get('override','');self.at=job.get('at',-1);self.ref_sha='';self.inputs=deque(maxlen=12)
        if job['study']=='swap':
            ref=ROOT/'native/trials'/job['reference']/(case['id']+'.npz');self.ref_sha=digest(ref)
            with np.load(ref,allow_pickle=False) as z:
                assert str(z['checkpoint'])==self.sha;self.reference={k:z[k].copy() for k in ('base','a','initial','q','front','wrist','launch','tokens','fork_tick','fork_physics')}
        self.teacher_phases={};self.teacher_sha=''
        if job['schedule']=='pinned':
            src=ROOT/'native/trials'/job['reference']/(case['id']+'.npz');self.teacher_sha=digest(src)
            with np.load(src) as ref:
                self.teacher_phases={int(t)//20:int(t)%20 for t in ref['launch'] if t%20}
        self.obsq=[];self.fh=[];self.wh=[];self.shots=[];self.ft=[];self.z=[];self.observed=[];self.a=[];self.request=[];self.queued=[];self.launch=[];self.tokens=[];self.plans=[];self.updates=[];self.ages=[];self.scores=[];self.fingerprints=[];self.fticks=[];self.override_tokens=[];self.discarded=[];self.end_time=None

    def record_observation(self):
        q=self.obs['state'];t=self.t;self.obsq.append(q.copy());self.fh.append(array_hash(self.obs['img']));self.wh.append(array_hash(self.obs['wrist']))
        if t%5==0 or t==self.cap or self.obs.get('done') or (self.at>=0 and abs(t-self.at)<=7):
            self.shots.append(np.stack([self.obs[k][::4,::4] for k in ('img','wrist')]));self.ft.append(t)
        if t in (15,75):self.fingerprints.append(self.env.fingerprint());self.fticks.append(t)

    def step(self,base):
        t=self.t;ref=self.reference;job=self.job;current=base.cpu().numpy().copy();self.z.append(current)
        if ref is not None and t<self.at and t<len(ref['base']):base=torch.as_tensor(ref['base'][t],device='cuda')
        args={}
        if job['schedule']=='pinned':args['force_start']=t%20 in (0,self.teacher_phases.get(t//20,10))
        if t==self.at:
            assert self.launch[-1]==t-5 and self.launch[-2]==t-15
            donor={'previous':self.tokens[-2],'sham':self.tokens[-1],'zero':np.zeros(96,'f')}[self.override].copy()
            self.discarded.append(self.tokens[-1].copy());self.override_tokens.append(donor.copy());args=dict(force_start=False,active_override=donor)
        command,info=self.actor.step_base(base,t,**args);command=np.asarray(command,dtype='f');plan=np.asarray(info['plan'],dtype='f');age=int(info['age']);launch=bool(info['start']);token=np.asarray(info['token'],dtype='f')
        assert command.shape==(7,) and abs(command[-1])==1 and np.max(np.abs(command))<=1 and np.isfinite(command).all() and plan.shape==(20,7) and token.shape==(96,)
        if launch:
            self.launch.append(t);self.tokens.append(token.copy())
        if launch or t==self.at:
            self.updates.append(t);self.plans.append(plan.copy())
        assert age==t-self.launch[-1]
        if job['kind']=='command':
            if job['study']=='direct':np.testing.assert_allclose(command,plan[age],rtol=1e-5,atol=1e-5)
            else:np.testing.assert_array_equal(command,plan[age])
        applied=command.copy()
        if ref is not None and t<self.at and t<len(ref['a']):applied=ref['a'][t].copy()
        self.request.append(command.copy());self.a.append(applied);self.queued.append(plan[age].copy());self.prev=applied;self.ages.append(age);self.observed.append(np.asarray(info['observed'],np.float32));self.scores.append(float('nan') if info['score'] is None else float(info['score']));self.t+=1
        return applied

    def finish(self):
        self.record_observation();result=self.env.terminal();named=self.env.metrics();assert bool(named['clauses'][-1].all())==result
        job=self.job;c=self.case;w=ROOT/'native/trials'/job['tag']/(c['id']+'.npz');n=self.t;cuts=np.asarray(self.launch)
        for block in range(n//20):
            phases=cuts[cuts//20==block]%20;assert len(phases)==2 and phases[0]==0 and 5<=phases[1]<=15;assert job['schedule']!='fixed' or phases[1]==10
        assert len(cuts[(cuts%20)==0])==len(range(0,n,20))
        fields=dict(id=c['id'],suite=c['suite'],task=c['task'],layout=c['layout'],instruction=self.instruction,study=job['study'],kind=job['kind'],schedule=job['schedule'],tag=job['tag'],seed=job['seed'],budget=job['budget'],checkpoint=self.sha,initial=self.initial,final=self.env.signature(),max_steps=self.cap,steps=n,goal=result,elapsed=time.monotonic()-self.start,q=self.obsq,front=self.fh,wrist=self.wh,a=self.a,requested=self.request,queued=self.queued,launch=self.launch,tokens=np.asarray(self.tokens,np.float32),update_ticks=self.updates,plans=self.plans,age=self.ages,score=self.scores,base=self.z,observed=self.observed,frames=self.shots,frame_ticks=self.ft,fork_physics=np.asarray(self.fingerprints,dtype='U64'),fork_tick=np.asarray(self.fticks,int),override_tick=self.at,override_kind=self.override,override_token=np.asarray(self.override_tokens,np.float32).reshape(-1,96),replaced_token=np.asarray(self.discarded,np.float32).reshape(-1,96),parent_trace_sha=self.ref_sha,teacher_trace_sha=self.teacher_sha,teacher_second_block=list(self.teacher_phases.keys()),teacher_second_phase=list(self.teacher_phases.values()),objects=named['objects'],targets=np.array(named['targets'],int),clauses=named['clauses'],bd_goal=json.dumps(named['goals']),grasp=named['grasp'],rise=named['rise'])
        atomic_npz(w,fields);atomic_json(ROOT/'native/digests'/job['tag']/(c['id']+'.json'),dict(sha256=digest(w),bytes=w.stat().st_size));self.reference=None


def all_jobs(spec,cases,extra):
    variants=list(spec['variants'])
    if extra.exists():variants+=json.loads(extra.read_text())['variants']
    # Round-robin balanced eight-case tranches across all available frozen treatments.
    for j in range(0,len(cases),8):
        for v in variants:
            for cid in v['cases'][j:j+8]:yield v,cases[cid]


def run(args):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    root=ROOT/'native';spec=json.loads((root/args.manifest).read_text());cases={c['id']:c for c in json.loads((root/'roster.json').read_text())['nominal']};regs=Registry();lang=Language(root/'inputs');width=args.width;pool=ThreadPoolExecutor(max_workers=width);envs=list(pool.map(lambda x:NativeEnvironment(args.port+x),range(width)));active=[None]*width;done={(p.parent.name,p.stem) for p in (root/'digests').glob('*/*.json')};extra=root/args.extra;tic=0;core_keys={(v['tag'],cid) for v in spec['variants'] for cid in v['cases']}
    try:
        while True:
            if any(x is None for x in active):
                running={(x.job['tag'],x.case['id']) for x in active if x is not None};pick=[];ready={};jobs=list(all_jobs(spec,cases,extra))
                if core_keys<=done and not (root/args.marker).exists():atomic_json(root/args.marker,dict(count=len(core_keys)))
                unavailable=done|running
                for job,case in jobs:
                    if (job['tag'],case['id']) in unavailable:continue
                    tag=job['tag'];cid=case['id'];p=root/'trials'/tag/(cid+'.npz');receipt=root/'digests'/tag/(cid+'.json')
                    key=str(weight_path(job))
                    if key not in ready:ready[key]=Path(key).with_suffix('.json').exists()
                    if not ready[key]:continue
                    if any(not (ROOT/sibling).is_file() for sibling in job.get('required_siblings',[])):continue
                    if p.exists():
                        if not receipt.exists():atomic_json(receipt,dict(sha256=digest(p),bytes=p.stat().st_size))
                        done.add((tag,cid));continue
                    if 'reference' in job and (job['reference'],cid) not in done:
                        if not (root/'digests'/job['reference']/(cid+'.json')).is_file():continue
                        done.add((job['reference'],cid))
                    pick.append((job,case));
                    if len(pick)==active.count(None):break
                free=[i for i in range(width) if active[i] is None];pairs=list(zip(free,pick))
                def reset(pair):
                    i,(_,c)=pair;return envs[i].reset(c['suite'],c['task'],c['layout'])
                for (i,(job,c)),obs in zip(pairs,pool.map(reset,pairs)):
                    active[i]=Episode(job,c,envs[i],lang,regs,obs)
                if all((v['tag'],c['id']) in done for v,c in jobs) and not any(active):
                    if args.exit_when_complete:return
                    time.sleep(5);continue
            live=[i for i,x in enumerate(active) if x is not None]
            if not live:time.sleep(4);continue
            eps=[active[i] for i in live];front=[];wrist=[]
            for e in eps:
                e.record_observation();front.append(rgb56(e.obs['img']));wrist.append(rgb56(e.obs['wrist']))
            pad=(args.batch_width or width)-len(eps)
            assert pad>=0
            with torch.inference_mode():
                def to(x):return torch.as_tensor(np.stack(x),device='cuda')
                f,w=regs.base.frame_tokens(to(front+front[-1:]*pad),to(wrist+wrist[-1:]*pad));hist=[]
                for i,e in enumerate(eps):
                    e.inputs.append((f[i],w[i],torch.as_tensor(e.obs['state'],device='cuda'),torch.as_tensor(e.prev,device='cuda')));values=[e.inputs[0]]*(12-len(e.inputs))+list(e.inputs);hist.append([torch.stack(q) for q in zip(*values)])
                batch=hist+[hist[-1]]*pad;goal=to([e.lang for e in eps]+[eps[-1].lang]*pad);base=regs.base.encode_tokens(*(torch.stack(v) for v in zip(*batch)),goal)[:,-1]
                commands=[e.step(base[i]) for i,e in enumerate(eps)]
            next_obs=list(pool.map(lambda z:z[0].env.step(z[1]),zip(eps,commands)));finished=[]
            for i,obs in zip(live,next_obs):
                e=active[i];e.obs=obs
                if obs['done'] or e.t==e.cap:finished.append((i,e))
            list(pool.map(lambda x:x[1].finish(),finished))
            for i,e in finished:done.add((e.job['tag'],e.case['id']));active[i]=None
            if time.monotonic()-tic>=45:
                print('physical trajectories',len(done),'busy',len(live),'tags',[e.job['tag'] for e in eps],flush=True);tic=time.monotonic()
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--width',type=int,default=8);parser.add_argument('--port',type=int,default=31920);parser.add_argument('--batch-width',type=int,default=None);parser.add_argument('--exit-when-complete',action='store_true');parser.add_argument('--manifest',default='panels.json');parser.add_argument('--extra',default='secondary.json');parser.add_argument('--marker',default='core.complete');run(parser.parse_args())
