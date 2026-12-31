"""Native consequence-calibrated, bounded sequence correction on two fixed OpenPI motors."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,sys,time
import numpy as np
from bank import ROOT,Encoded
from deploy import pixels,Sim,random_field
from fit import OUT
from native import CarePolicy,increment,normalize

DEST=OUT/'consequence'
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def pivot(c):
    k=f'care-switch/{c["suite"]}/{c["task"]}/{c["init"]}'
    return (16,32,48,64)[int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],'little')%4]
def roster(split):
    items=[c for c in json.loads((ROOT/'native_protocol.json').read_text())['final']['cases'] if c['init']==18]
    if split=='repeat':items=[c for c in items if c['task'] in (0,2,4,6)]
    if split in ('fit','validation'):items=[c for c in items if c['suite']!='10' and c['task'] in (0,1,2,4,6,8)]
    order=[0,4,2,6,1,3,5,7,8,9];items.sort(key=lambda c:(order.index(c['task']),c['suite']))
    return [dict(c,init=i,id=f"{c['suite']}_t{c['task']:02d}_i{i}") for c in items for i in {'fit':(2,30),'validation':(14,),'test':(46,),'repeat':(41,)}[split]]
def run(envs,pool,pair,enc,norm,cases,split,role,seed,gates):
    n=len(cases);out=DEST/split/str(seed);out.mkdir(parents=True,exist_ok=True)
    def reset(k):
        c=cases[k];e=envs[k];o=e.fresh_reset(c['suite'],c['task'],c['init'])
        return o,[e.fingerprint(),*(digest(o[t]) for t in ('img','wrist','state'))]
    start=list(pool.map(reset,range(n)));obs=[v[0] for v in start];init=[v[1] for v in start]
    horizon=[o['max_steps'] for o in obs];names=[o['task'] for o in obs];at=np.array([pivot(c) for c in cases])
    # Same four-sample numerical batch shape across donor arms and early terminations.
    hist=[deque(maxlen=5) for _ in cases];previous=[None]*n;active=np.ones(n,bool)
    prior=np.zeros((n,10,32),'f');issued=np.zeros((n,10,7),'f');alphas=np.zeros(n,'f')
    prefix=[hashlib.sha256() for _ in cases];commands=[hashlib.sha256() for _ in cases]
    rows=[dict(q=[],actions=[],starts=[],alpha=[],issued=[],front=[],wrist=[],ticks=[],decision_ticks=[],decision_values=[],decision_features=[]) for _ in cases]
    features=[None]*n;decision=[None]*n;dec_state=[None]*n;done=[False]*n
    for t in range(max(horizon)+1):
        for i in np.flatnonzero(active):
            o=obs[i];q=o['state'];r=rows[i];r['q'].append(q.copy())
            if t<=at[i]:
                for a in (o['img'],o['wrist'],q):prefix[i].update(np.ascontiguousarray(a).tobytes())
            if t%8==0 or o.get('done') or t==horizon[i]:
                r['front'].append(o['img'][::6,::6].copy());r['wrist'].append(o['wrist'][::6,::6].copy());r['ticks'].append(t)
            if o.get('done') or t==horizon[i]:
                active[i]=False;done[i]=bool(o.get('done'));continue
            if t%2==0:
                qn=enc.scaled(q,'q');d=normalize(increment(q,previous[i] if previous[i] is not None else q)[0],norm)
                ids,mask=enc.prompt(names[i],qn);hist[i].append((pixels(o),qn,d,ids,mask))
            previous[i]=q.copy()
        ids_active=np.flatnonzero(active)
        if not len(ids_active):break
        if t%8==0:
            batch=np.resize(ids_active,4)
            sample=[list(hist[i]) for i in batch]
            parts=[[np.stack(v) for v in zip(*([seq[0]]*(5-len(seq))+seq))] for seq in sample]
            rgb,q,d,language,mask=[np.stack(v) for v in zip(*parts)]
            noise=np.stack([random_field(cases[i],t) for i in batch]);age=np.full(4,8 if t else 0,'i')
            plans=[];physical=[];latent=None
            for pol in pair:
                v=pol.vision(pol.params,rgb);pr,valid,h,_=pol.mix(pol.params,v,q,d,language,mask,prior[batch],age)
                raw=np.asarray(pol.motor(pol.params,pr,valid,noise));plans.append(raw);physical.append(enc.physical(raw));latent=np.asarray(h)
            for j,i in enumerate(ids_active):
                if t==at[i] or (split=='repeat' and t>at[i] and (t-at[i])%48==0):
                    current=np.r_[latent[j],q[j,-1],d[j,-1],physical[0][j].flatten(),(physical[1][j]-physical[0][j]).flatten()].astype('f')
                    if t==at[i]:
                        features[i]=current;dec_state[i]=envs[i].fingerprint()
                    if role in ('plan','context'):
                        decision[i]=gates[role].decide(current)
                    else:decision[i]=float(role)
                    rows[i]['decision_ticks'].append(t);rows[i]['decision_values'].append(decision[i]);rows[i]['decision_features'].append(current)
                alpha=(decision[i] or 0.) if t>=at[i] and (split=='repeat' or t<at[i]+48) else 0.
                # Physical arm interpolation, tie in discrete gripper resolved by the base proposal.
                a=(1-alpha)*physical[0][j]+alpha*physical[1][j]
                a[:,6]=physical[1 if alpha>.5 else 0][j,:,6]
                prior[i]=(1-alpha)*plans[0][j]+alpha*plans[1][j];issued[i]=a
                rows[i]['starts'].append(t);rows[i]['alpha'].append(alpha);rows[i]['issued'].append(a.copy())
        for i in ids_active:
            a=issued[i,t%8];rows[i]['actions'].append(a.copy())
            if t<at[i]:commands[i].update(np.ascontiguousarray(a).tobytes())
        for i,o in zip(ids_active,pool.map(lambda j:envs[j].step(issued[j,t%8]),ids_active)):obs[i]=o
    for i,c in enumerate(cases):
        p=out/f'{c["id"]}_{role}.npz'
        with p.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,**rows[i],case=json.dumps(c),initial=init[i],goal=int(done[i]),pivot=at[i],features=features[i] if features[i] is not None else np.zeros(219,'f'),
                 reached=features[i] is not None,selected=rows[i]['decision_values'][0] if rows[i]['decision_values'] else -1.,prefix_sha=prefix[i].hexdigest(),command_sha=commands[i].hexdigest(),
                 decision_fingerprint=dec_state[i] or '',seed=seed,role=role)
        p.with_suffix('.part').replace(p)
def main(phase):
    from consequence_gate import Gate
    DEST.mkdir(exist_ok=True);norm=json.loads((OUT/'delta.json').read_text());enc=Encoded(json.loads((ROOT/'normalization.json').read_text()))
    envs=[Sim(30970+i,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(ROOT/'sim_server.py'),log=str(DEST/f'engine{i}.log')) for i in range(4)]
    try:
        with ThreadPoolExecutor(4) as pool:
            for split in (('fit','validation') if phase=='source' else (phase,)):
                roles=('0','0.5','1') if phase=='source' else ('0','1','context','plan')
                gates={} if phase=='source' else {m:Gate.load(DEST,m) for m in ('context','plan')}
                cases=roster(split)
                for seed in (11,22,33):
                    pair=[CarePolicy(seed,k) for k in ('stock','sensory')]
                    for role in roles:
                        todo=[c for c in cases if not (DEST/split/str(seed)/f'{c["id"]}_{role}.npz').exists()]
                        for j in range(0,len(todo),4):
                            run(envs,pool,pair,enc,norm,todo[j:j+4],split,role,seed,gates)
                    del pair
                (DEST/f'{split}.complete').touch()
    finally:
        for env in envs:env.close()
if __name__=='__main__':main(sys.argv[1])
