"""Parallel whole-task LIBERO execution and terminal-only on-policy ACT updates."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,time,math,os,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from model import D,K,Z,SIGMA,Policy,feasible,common_noise,episode_feasible
from fit import R,ARMS,SEED,sha,dump,weights
from sim_client import Sim
def logz(z,mean):
    return (-.5*((z-mean)/SIGMA).square()-math.log(SIGMA)-.5*math.log(2*math.pi)).sum(-1)
def th(values):return torch.as_tensor(np.asarray(values),device='cuda')
def init_pool(width,base_port=33700,evidence_root=R):
    os.environ.update(LIBERO_CONFIG_PATH=str(R/'cfg'),PYTHONPATH='/opt/aktok_recovery_sim/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
    pool=ThreadPoolExecutor(width)
    def boot(i):return Sim(base_port+i,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(R/'code/native_server.py'),log=str(evidence_root/'logs'/f'sim{i}.log'))
    engines=list(pool.map(boot,range(width)))
    def warm(sim):
        values=[]
        for _ in range(3):
            initial=sim.fresh_reset('spatial',9,5)
            values.append((sim.fingerprint(),hashlib.sha256(initial['img'].tobytes()+initial['wrist'].tobytes()+initial['state'].tobytes()).hexdigest()))
        assert values[1]==values[2],('unsettled native renderer',values)
        return values
    starts=list(pool.map(warm,engines));assert len({tuple(x[-1]) for x in starts})==1,'renderer lanes disagree after warmup'
    dump(evidence_root/'profiles/renderer_warm.json',dict(suite='spatial',task=9,layout=5,role='off-roster preflight',initial_hashes=starts))
    return pool,engines
def history(tr):
    b=tr.get('prefix_body',[])+tr['body'];return ([b[0]]*5+b)[-5:]
def make(case,obs,initial):
    return dict(case=case,obs=obs,goal=obs['task'],initial=initial,
       initial_views=hashlib.sha256(obs['img'].tobytes()+obs['wrist'].tobytes()).hexdigest(),
       realq=[],action=[],launch=[],optional=[],renew=[],age=[],left=[],due=[],body=[],z=[],mean=[],zlp=[],clp=[],owner=[],film=[],film_ticks=[],selected_native_rgb=[],selected_native_ticks=[],
       left_now=0,last=None,queue=None,active=True,queries=0,delta=None,wall=time.monotonic())
@torch.inference_mode()
def collect(m,group,engines,pool,stage,role,out,checkpoint,goals,cadence=10,force_fixed=False,sample_mode=None,episode_budget=False,prefix=None):
    adaptive=m.geometric and not force_fixed
    def reset(i):
        c=group[i];o=engines[i].fresh_reset(c['suite'],c['task'],c['layout']);assert c['layout']<o['n_init'] and c['horizon']==o['max_steps']
        x=make(c,o,engines[i].fingerprint());x['limit']=c['horizon']
        if prefix is not None:
            current,past,cut=prefix(c,engines[i],o,x['initial'])
            x.update(obs=current,prefix_past=past,limit=c['horizon']-cut,prefix_controls=cut,handoff_sha256=engines[i].fingerprint())
        return x
    tr=list(pool.map(reset,range(len(group))))
    if prefix is not None and m.geometric:
        for x in tr:
            hist=x.pop('prefix_past')
            if hist:
                imgs=th(np.array([[o['img'],o['wrist']] for o in hist])[None])
                qs=(th(np.array([o['state'] for o in hist])[None])-m.qm)/m.qs
                gs=F.one_hot(th([goals[x['goal']]]).long(),D).float()
                with torch.autocast('cuda',dtype=torch.bfloat16):prefix_body=m.body(m.encode(imgs),qs,gs)
                x['prefix_body']=list(prefix_body[0].cpu().numpy())
    for tick in range(max(c['horizon'] for c in group)):
        active=[i for i,x in enumerate(tr) if x['active']]
        if not active:break
        sense=active if m.geometric else [i for i in active if tick%cadence==0]
        sense_index={i:j for j,i in enumerate(sense)}
        if sense:
            im=np.stack([[tr[i]['obs']['img'],tr[i]['obs']['wrist']] for i in sense])[:,None]
            q=(th([tr[i]['obs']['state'] for i in sense]).float()-m.qm)/m.qs
            g=F.one_hot(th([goals[tr[i]['goal']] for i in sense]).long(),D).float()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                v=m.encode(th(im))[:,0];body=m.body(v[:,None],q[:,None],g)[:,0]
            bod=body.cpu().numpy()
            for i,x in zip(sense,bod):tr[i]['body'].append(x)
            win=th([history(tr[i]) for i in sense]) if m.geometric else None
            pst=m.states(win,route=True) if m.geometric else None
            motor_p=m.states(win,route=False) if m.geometric else None
        openings=[]
        for i in active:
            x=tr[i];age=0 if x['last'] is None else tick-x['last'];phase=tick%60
            if i not in sense_index:x['body'].append(np.zeros(D,'f'))
            last_due=x['queue'][min(age,K-1)].copy() if x['queue'] is not None else np.zeros(7,'f')
            opt=False;lp=0.;owner=x['queries']-1
            if adaptive:
                if (tick==0 if episode_budget else phase==0):x['left_now']=x['case']['horizon']//10 if episode_budget else 6;opened=True
                else:
                    yes,no=(episode_feasible(x['case']['horizon'],tick,age,x['left_now']) if episode_budget else feasible(phase,age,x['left_now']));opt=bool(yes and no)
                    if opt:
                        j=sense_index[i];scaled_age=age*.2 if episode_budget else age;scaled_left=x['left_now']*6/(x['case']['horizon']//10) if episode_budget else x['left_now']
                        logit=m.clock(pst[j:j+1],th(last_due[None]),th([scaled_age]).float(),th([scaled_left]).float())[0]+math.log(yes/no)
                        opened=common_noise(x['case']['noise'],stage,tick,'hazard')<float(logit.sigmoid());lp=float(F.logsigmoid(logit if opened else -logit))
                    else:opened=bool(yes)
            else:opened=tick%cadence==0
            x['optional'].append(opt);x['renew'].append(opened);x['owner'].append(owner);x['clp'].append(lp);x['age'].append(age);x['left'].append(x['left_now']);x['due'].append(last_due)
            if opened:openings.append(i)
        if openings:
            ids=[sense_index[i] for i in openings];p=pst[ids] if m.geometric else None
            mean=m.mean(body[ids,None],p)
            noise=th([common_noise(tr[i]['case']['noise'],stage,tr[i]['queries'],'latent') for i in openings])
            if sample_mode=='zero':mean=torch.zeros_like(mean)
            z=mean+SIGMA*noise if role=='source' or sample_mode is not None else mean
            motor=motor_p[ids] if m.geometric else None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=m.plan(v[ids],q[ids],g[ids],motor,z).clamp(-1,1)
                if role=='source' and tick==0:
                    original=m.plan(v[ids],q[ids],g[ids],motor,mean).clamp(-1,1)
                    delta=(y[:,:10,:6]-original[:,:10,:6]).square().mean((1,2)).sqrt().cpu().numpy()
                    for i,c in zip(openings,delta):tr[i]['delta']=float(c)
                    if m.arm!='native':
                        tr[openings[0]]['anchor']=(v[ids].clone(),q[ids].clone(),g[ids].clone(),None if win is None else win[ids].clone(),z.clone(),y.clone(),mean.clone())
            y[:,:,-1]=torch.where(y[:,:,-1]>0,1.,-1.)
            for j,i in enumerate(openings):
                x=tr[i];x['queue']=y[j].cpu().numpy();x['last']=tick;x['queries']+=1;x['left_now']-=int(adaptive)
                x['launch'].append(tick);x['z'].append(z[j].cpu().numpy());x['mean'].append(mean[j].cpu().numpy());x['zlp'].append(float(logz(z[j],mean[j])))
        acts=[]
        for i in active:
            x=tr[i];o=x['obs'];ac=x['queue'][tick-x['last']];x['realq'].append(o['state']);x['action'].append(ac);acts.append(ac)
            if role=='held' and stage==2 and x['case']['id']=='spatial_t00_i17' and (tick%5==0 or x['renew'][-1]):
                x['selected_native_rgb'].append(np.stack([o['img'],o['wrist']]))
                x['selected_native_ticks'].append(tick)
            if tick%12==0:x['film'].append(np.concatenate((o['img'][::4,::4],o['wrist'][::4,::4]),axis=1));x['film_ticks'].append(tick)
        nxt=list(pool.map(lambda ia:engines[ia[0]].step(ia[1]),zip(active,acts)))
        for i,o in zip(active,nxt):
            x=tr[i];x['obs']=o;x['active']=not o['done'] and tick+1<x['limit']
            if not x['active']:x['completed_wall']=time.monotonic()-x['wall']
    for i,x in enumerate(tr):
        engines[i]._send(dict(cmd='act_goal'));flags=engines[i]._recv();success=bool(all(flags));assert success==x['obs']['success']
        x['success']=success;steps=len(x['action']);la=np.asarray(x['launch'])
        if adaptive and episode_budget:
            assert max(np.diff(np.r_[la,steps]))<=K and len(la)<=x['case']['horizon']//10
            if steps==x['case']['horizon']:assert len(la)==steps//10
        elif adaptive:
            for b in range(steps//60):assert sum((la>=60*b)&(la<60*(b+1)))==6
        else:assert la.tolist()==list(range(0,steps,cadence))
        c=x['case'];p=out/(c['id']+'.npz');p.parent.mkdir(exist_ok=True,parents=True)
        fields=('realq','action','launch','optional','renew','age','left','due','z','mean','zlp','clp','owner','film','film_ticks')
        data={k:np.asarray(x[k]) for k in fields};data['coefficient']=np.full(len(la),1 if success else -1,dtype='i1')
        if x['selected_native_rgb']:
            x['selected_native_rgb'].append(np.stack((x['obs']['img'],x['obs']['wrist'])));x['selected_native_ticks'].append(steps)
            data['selected_native_rgb']=np.stack(x['selected_native_rgb']);data['selected_native_ticks']=np.array(x['selected_native_ticks'])
        if role=='source':
            data['body']=np.asarray(x['body'],dtype='f')
            if 'prefix_body' in x:data['prefix_body']=np.asarray(x['prefix_body'],dtype='f')
            if 'anchor' in x:
                for k,tensor in enumerate(x['anchor']):
                    if tensor is not None:data[f'anchor_{k}']=tensor.detach().float().cpu().numpy()
        with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**data)
        p.with_suffix('.part').replace(p)
        dump(p.with_suffix('.json'),dict(case_id=c['id'],success=int(success),goals=flags,stage=stage,role=role,arm=m.arm,seed=SEED,initial_sha256=x['initial'],sensors_sha256=x['initial_views'],checkpoint_sha256=checkpoint,raw_sha256=sha(p),controls=steps,plans=len(la),horizon=c['horizon'],native_wall_seconds=x['completed_wall'],latent_action_rms=x['delta'],noise=c['noise'],instruction=x['goal'],episode_budget=episode_budget,teacher_controls=x.get('prefix_controls',0),handoff_sha256=x.get('handoff_sha256'),cadence=('episode1to100' if episode_budget else 'learned6per60' if adaptive else cadence),held_latent=('sample_'+str(sample_mode) if sample_mode else ('sample' if role=='source' else 'mean'))))
    return tr
