"""Matched source-only optimization of the actuator, using physical paired terminal returns."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from policy import input_vector,RatePolicy,PaceHead
from register import FORK,ROOT,SEEDS,seal,sha

CHECKS=(40,100,240,480)
PRICES=(-.12,-.04,0.,.04,.12,.24)


def design():
    seal(ROOT/'training_protocol.json',dict(steps=max(CHECKS),batch=32,seed=list(SEEDS),
        updates=list(CHECKS),price=list(PRICES),adamw_lr=.001,weight_decay=.02,
        outcome='Two binary paired terminal differences (half-speed, hold) minus ordinary. All exact, reached forks, including all ties. No terminal duration, privileged object identity, task ID, future image or physical reward at inference.',
        sampling='Uniform inverse empirical CDF vs 1+4×(max−min) over these three source terminal payoffs. Identical seeds, initial states, minibatch size, number of optimizer updates, uniform random quantiles and checkpoint sweep. Consequence weights only affect draws during training.',
        selection='Maximize task-balanced validation goal fraction. Tie-break by lower absolute validation regret prediction MSE, lower intervention frequency, smaller checkpoint, then smaller absolute price. Same rules for all seeds and samplers. Nonparametric constant normal/half/hold and source-marginal most successful action included.',
        external='All returned held-out fork scores at 21/43 are prediction-only. Live physical end-to-end scores at 38/46 perform actual selected four-tick rate adjustments following each eligible query. Each study retains its own denominators.'))


def load(split):
    base=FORK/split/'release'
    record=json.loads((base/'verified.json').read_text())
    for f in ('rewards.npz','compact.npz'):assert sha(base/f)==record['files'][f]
    with np.load(base/'compact.npz') as data,np.load(base/'rewards.npz')as ret:
        assert np.array_equal(data['id'],ret['ids'])
        assert set(data['split'])=={split}
        arms=list(ret['arms']);g=ret['goals'][:,[arms.index(k)for k in ('normal','slow','hold')]].astype('f')
        x=np.stack([input_vector({k:data[k][i]for k in ('mixed','delta','axis','bend','signed','margin')},
              data['sensor_q'][i,-1],data['sensor_prev'][i,-1],data['held'][i],int(data['age'][i])) for i in range(len(g))])
        ids=data['id'].tolist();groups=[f'{s}_{t}'for s,t in zip(data['suite'],data['task'])]
        return x,g,np.asarray(groups),ids,record['files']


def macro(a,groups):
    return float(np.mean([np.mean(a[groups==s])for s in sorted(set(groups))]))


def performance(g,groups,choice):
    out=g[np.arange(len(g)),choice]
    return dict(rows=len(choice),goals=int(out.sum()),task_macro=macro(out,groups),
                changed=int(np.sum(choice!=0)),slow=int(np.sum(choice==1)),holds=int(np.sum(choice==2)),
                gains=int(np.sum(out>g[:,0])),losses=int(np.sum(out<g[:,0])))


def curves(g,groups,values):
    for price in PRICES:
        c=np.c_[np.zeros(len(g)),values-price].argmax(1)
        yield price,performance(g,groups,c),c


def fit(root):
    torch.set_num_threads(1)
    x,g,groups,ids,fit_manifest=load('fit')
    v,vg,vgroup,vids,val_manifest=load('validation')
    assert not set(ids)&set(vids)
    xx=torch.from_numpy(x);y=torch.from_numpy(g[:,1:]-g[:,0,None])
    mean=xx.mean(0);scale=xx.std(0,unbiased=False).clamp_min(.01)
    xx=((xx-mean)/scale).clamp(-5,5);vv=((torch.from_numpy(v)-mean)/scale).clamp(-5,5)
    results={};bundles={}
    for seed in SEEDS:
        quant=np.random.default_rng(seed).random((max(CHECKS),32));init_sha=None
        for method in ('uniform','weighted'):
            torch.manual_seed(seed);net=PaceHead(xx.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
            weights=np.ones(len(x))if method=='uniform'else 1+4*np.ptp(g,axis=1)
            pick=np.searchsorted(np.cumsum(weights)/weights.sum(),quant)
            init=hashlib.sha256(b''.join(p.detach().numpy().tobytes()for p in net.parameters())).hexdigest()
            if init_sha:assert init==init_sha
            init_sha=init;best=None;curve=[];tag=method+str(seed)
            for step,idx in enumerate(pick,1):
                loss=nn.functional.mse_loss(net(xx[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
                if step not in CHECKS:continue
                with torch.no_grad():val=net(vv).numpy()
                err=macro(((val-(vg[:,1:]-vg[:,0,None]))**2).mean(1),vgroup)
                for price,perf,_ in curves(vg,vgroup,val):
                    key=(perf['task_macro'],-err,-perf['changed'],-step,-abs(price))
                    curve.append(dict(step=step,price=price,mse=err,**perf))
                    if best is None or best<key:
                        best=key
                        results[tag]=dict(selected=curve[-1],initial=init_sha,examples=len(ids),unique_sampled=int(len(set(pick.ravel()))),
                            informative_draws=int((np.ptp(g,axis=1)[pick]>0).sum()),uniform_quantile_hash=hashlib.sha256(quant.tobytes()).hexdigest(),
                            draws_sha256=hashlib.sha256(pick.tobytes()).hexdigest(),training_updates=max(CHECKS))
                        bundles[tag]=dict(state={k:t.detach().clone()for k,t in net.state_dict().items()},mean=mean,scale=scale,price=price)
            results[tag]['validation_sweep']=curve
    baseline=max(range(3),key=lambda k:macro(g[:,k],groups))
    report=dict(fit_rows=len(g),val_rows=len(vg),fit_informative=int(np.ptp(g,axis=1).sum()),val_informative=int(np.ptp(vg,axis=1).sum()),
         fit_counts=g.sum(0).tolist(),val_counts=vg.sum(0).tolist(),fit_ids=ids,val_ids=vids,
         source=fit_manifest,validation=val_manifest,source_best_constant=baseline,heads=results)
    seal(root/'fit.json',report)
    tmp=root/'heads.partial';torch.save(bundles,tmp);tmp.replace(root/'heads.pt')
    seal(root/'weights_lock.json',dict(weights=sha(root/'heads.pt'),fit=sha(root/'fit.json'),registered=sha(root/'protocol.json'),
         fit_protocol=sha(root/'training_protocol.json'),program=sha(Path(__file__)),inference=sha(Path(__file__).with_name('policy.py'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--register',action='store_true')
    a=p.parse_args();design()
    if not a.register:
        if a.wait:
            while not all((FORK/s/'release/verified.json').exists()for s in ('fit','validation')):time.sleep(20)
        if not (ROOT/'weights_lock.json').is_file():fit(ROOT)
