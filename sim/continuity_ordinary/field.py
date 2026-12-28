"""Train boundary credit at ordinary control opportunities under the deployed motor."""
import json
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
import torch
from natural import case_name,digest,infer,seed_at
from forks import emit
from native import execute
from reader import Reader,VisualClock
from path_model import fit,sha,SEEDS,load_data

NEW={'ordinary_geometry':'geometry','ordinary_direct':'direct'}

def write_json(path,data):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def reference(root,case,sim,conn,reader):
    path=root/'reference'/(case_name(case)+'.npz')
    if path.exists():return
    obs=sim.fresh_reset(case['suite'],case['task'],case['init']);initial=sim.fingerprint()
    ims=deque(maxlen=8);qs=deque(maxlen=8);prev=deque(maxlen=7)
    times=[];states=[];features=[];contexts=[];plans=[];u=[];queries=[]
    for t in range(obs['max_steps']):
        ims.append(obs['img'][::2,::2].copy());qs.append(obs['state'].copy())
        if t%6==0:
            active=infer(conn,obs,seed_at(case,len(queries),'field-source'))['plan'];queries.append(t);plans.append(active)
        if t%12==2:
            x,c=reader.camera.prefix(ims,qs,prev,active,obs['task'])
            features.append(x);contexts.append(c);times.append(t);states.append(sim.fingerprint())
        cmd=active[t-queries[-1]].copy();u.append(cmd);prev.append(cmd);obs.update(sim.step(cmd))
        if obs['done']:break
    eligible=np.flatnonzero(np.array(times)+10<len(u))
    if len(eligible)<4:raise ValueError((case,len(eligible)))
    desired=np.rint(np.quantile(np.arange(len(eligible)),[.15,.38,.62,.85])).astype(int)
    selected=[]
    for j,value in enumerate(desired):
        lower=selected[-1]+1 if selected else 0
        selected.append(int(np.clip(value,lower,len(eligible)-(4-j))))
    chosen=eligible[selected]
    assert len(np.unique(chosen))==4
    emit(path,**case,times=times,states=states,features=features,contexts=contexts,plans=plans,
        queries=queries,action=u,chosen=chosen,initial=initial,success=bool(obs['success']),horizon=obs['max_steps'])
    print('reference',path.stem,len(times),flush=True)


def branch(root,case,sim,conn):
    key=case_name(case);r=load_data(root/'reference'/(key+'.npz'))
    for ix in r['chosen']:
        start=int(r['times'][ix]);anchor=start-2
        for mode in ['late','early']:
            path=root/'branches'/f'{key}_at{start}_{mode}.npz'
            if path.exists():continue
            obs=sim.fresh_reset(case['suite'],case['task'],case['init'])
            assert sim.fingerprint()==str(r['initial'])
            for cmd in r['action'][:start]:obs.update(sim.step(cmd))
            fingerprint=sim.fingerprint()
            assert fingerprint==str(r['states'][ix]),(key,start,'prefix')
            ncall=int((r['queries']<=anchor).sum());active=r['plans'][ncall-1];launch=anchor
            cut=start if mode=='early' else anchor+10
            future=[];queries=[]
            for t in range(start,int(r['horizon'])):
                if t==cut or (t>=anchor+12 and (t-anchor)%6==0):
                    active=infer(conn,obs,seed_at(case,ncall+len(queries),'field-source'))['plan'];queries.append(t);launch=t
                cmd=active[t-launch].copy();future.append(cmd);obs.update(sim.step(cmd))
                if obs['done']:break
            emit(path,key=key,ix=ix,start=start,mode=mode,initial=fingerprint,action=future,queries=queries,
                success=bool(obs['success']),end=start+len(future))
    print('forks',key,flush=True)


def merged(samples):
    return {k:np.stack([r[k] for r in samples]) for k in samples[0]}


def prepare(root,foundation,spec):
    old=load_data(foundation/'inputs.npz');old_utility=np.load(foundation/'utility_labels.npy')
    rows=[];cal=[];contexts=[];outcomes=[]
    for case in spec['source']:
        key=case_name(case);r=load_data(root/'reference'/(key+'.npz'))
        if case['split']=='train':
            cal.extend(r['features']);contexts.extend(r['contexts'])
        for ix in r['chosen']:
            t=int(r['times'][ix]);target=np.zeros((2,10,7),'f');mask=np.zeros((2,10),bool);ys=[];wins=[]
            for j,mode in enumerate(['late','early']):
                z=load_data(root/'branches'/f'{key}_at{t}_{mode}.npz')
                assert str(z['initial'])==str(r['states'][ix]) and int(z['start'])==t
                wins.append(int(z['success']));ys.append(float(z['success'])-.25*int(z['end'])/int(r['horizon']))
                n=min(10,len(z['action']));target[j,:n]=z['action'][:n];mask[j,:n]=True
            outcomes.append(dict(case=key,at=t,split=case['split'],success=wins,utility=ys))
            rows.append(dict(split=case['split'],task=case['suite']+'_'+str(case['task']),key=key+'_at'+str(t),eligible=True,
                x=r['features'][ix],context=r['contexts'][ix],future=target,valid=mask,success=np.array(ys,dtype='f')))
    new=merged(rows)
    # Equal numbers of ordinary samples in two copies, preserving group membership.
    # Validation uses only new native opportunities and has no duplicated histories.
    tr=old['split']=='train';ordinary=new['split']=='train'
    d={k:np.concatenate([(old_utility if k=='success' else old[k])[tr],new[k],new[k][ordinary]]) for k in new}
    emit(root/'fit_inputs.npz',**d);emit(root/'calibration.npz',x=cal,context=contexts)
    write_json(root/'source_outcomes.json',outcomes)


@torch.inference_mode()
def scores(ensemble,x,c,kind):
    result=[]
    for model,ck in ensemble:
        parts=[]
        for a,b in zip(x.split(64),c.split(64)):
            v=model(((a-ck['mu'])/ck['sd']).clamp(-12,12),((b-ck['cm'])/ck['cs']).clamp(-12,12),kind)[0]
            parts.append(v.cpu().numpy())
        result.append(np.concatenate(parts))
    return np.mean(result,axis=0)


def train(root,foundation,spec,reader):
    prepare(root,foundation,spec);d=load_data(root/'fit_inputs.npz');q=load_data(root/'calibration.npz')
    x=torch.from_numpy(q['x']).float();c=torch.from_numpy(q['context']).float()
    lock={'protocol':sha(root/'protocol.json'),'samples':sha(root/'fit_inputs.npz'),'calibration':sha(root/'calibration.npz'),'models':{},'threshold':{}}
    for name,kind in NEW.items():
        path=root/'models'/name;path.mkdir(parents=True,exist_ok=True);ens=[];digests=[]
        for seed in SEEDS:
            fit(d,path,'full',kind,seed,True,factory=partial(VisualClock,style='adaptive'),minimum_step=25)
            f=path/f'full_{kind}_{seed}_ordered1.pt';ck=torch.load(f,weights_only=True)
            model=VisualClock(len(ck['cm']),'adaptive');model.load_state_dict(ck['weights']);ens.append((model.eval(),ck));digests.append(sha(f))
        lock['models'][name]=digests;lock['threshold'][name]=float(np.median(scores(ens,x,c,kind)))
    lock['threshold']['source_calibrated']=float(np.median(scores(reader.models['adaptive_geometry'],x,c,'geometry')))
    write_json(root/'fit_lock.json',lock)


def install(root,reader):
    lock=json.loads((root/'fit_lock.json').read_text())
    assert lock['protocol']==sha(root/'protocol.json') and lock['samples']==sha(root/'fit_inputs.npz')
    reader.models['source_calibrated']=reader.models['adaptive_geometry']
    reader.definitions['source_calibrated']=('adaptive','geometry')
    for name,kind in NEW.items():
        ens=[]
        for seed,digest in zip(SEEDS,lock['models'][name]):
            f=root/'models'/name/f'full_{kind}_{seed}_ordered1.pt';assert sha(f)==digest
            ck=torch.load(f,weights_only=True);model=VisualClock(len(ck['cm']),'adaptive');model.load_state_dict(ck['weights']);ens.append((model.eval(),ck))
        reader.models[name]=ens;reader.definitions[name]=('adaptive',kind)
    reader.lock['threshold'].update(lock['threshold'])


def run(folder,sim,conn):
    root=folder/'ordinary';foundation=folder.parent/'continuity_foundation'
    if not (root/'protocol.json').exists():return
    spec=json.loads((root/'protocol.json').read_text());reader=Reader(foundation)
    for d in ['reference','branches','live']:(root/d).mkdir(exist_ok=True)
    with np.load(folder/'new_language.npz') as z:
        for s,token,mask in zip(z['sentences'],z['tokens'],z['mask']):
            k=reader.camera.clean(s);v=token[mask].mean(0)
            if k not in reader.camera.ids:
                reader.camera.ids[k]=len(reader.camera.words);reader.camera.words=np.concatenate([reader.camera.words,v[None]])
            else:assert np.allclose(reader.camera.words[reader.camera.ids[k]],v,atol=.005)
    for case in spec['source']:reference(root,case,sim,conn,reader)
    for case in spec['source']:branch(root,case,sim,conn)
    if not (root/'fit_lock.json').exists():train(root,foundation,spec,reader)
    install(root,reader)
    # Use independent, episode-keyed fair coin decisions at every actual opportunity.
    original=reader.score
    for case in spec['evaluation']:
        for mode in spec['modes']:
            step=[0]
            def read(ims,robot,past,plan,task,name):
                if name!='blind_clock':return original(ims,robot,past,plan,task,name)
                rng=np.random.default_rng(seed_at(case,step[0],'field-blind'));step[0]+=1
                coin=float(rng.random());return coin,2 if coin>.5 else 10,0.
            reader.score=read
            execute(root/'live'/(case_name(case)+'_clean_'+mode+'.npz'),case,'clean',mode,sim,conn,reader)
    write_json(root/'native_complete.json',dict(source=len(spec['source']),evaluation=len(spec['evaluation']),modes=spec['modes']))
