"""Read grasp state from strictly observed histories. Never supplies a motor or timing policy."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
from argparse import ArgumentParser
import numpy as np
from scipy.stats import rankdata
from common import read,save,digest
from proprio_gate import observed

PROBES=('image','emission','turn','proprio','task_time')
LABELS=('grasp','held_lift')
LAM=(.001,.01,.1,1,10)


def load(root,split,labels=False):
    native=root/'native';base=read(native/'protocol.json');option=read(native/'intent/protocol.json')
    if split=='source':roster=[r for r in base['rows'] if r['split']=='source']+option['calibration'];archive='source'
    elif split=='old90':roster=[r for r in base['rows'] if r['split']=='test'];archive='test'
    else:roster=read(root/'coverage/protocol.json')['target'];archive=None
    assert len(roster)=={'source':120,'old90':90,'fresh54':54}[split]
    main={}
    if archive:
        with np.load(root/f'model/gates/{archive}_features.npz') as data:
            ids=data['ids'].tolist();em=data['emission'];times=data['times'];av=data['available']
            main={k:(em[i,1],int(times[i,1]),bool(av[i,1])) for i,k in enumerate(ids)}
    inputs={k:[] for k in ('image','history','proprio','task','time')};y=[];kept=[];missing=[];source={}
    for r in roster:
        key=r['id']
        if key in main:
            h,t,ok=main[key];raw=native/archive/('branches' if archive=='source' else 'sealed')/(key+'_carry.npz')
        else:
            folder=native/'intent/calibration' if split=='source' else root/'coverage/test'
            raw=folder/'carry'/(key+'.npz')
            with np.load(folder/'features'/(key+'.npz')) as f:
                assert str(f['id'])==key
                h=f['emission'][1];t=int(f['times'][1]);ok=bool(f['available'][1])
        if not ok:missing.append(key);continue
        with np.load(raw) as f:
            assert str(f['id'])==key and t==int(f['late']) and 0<=t<len(f['ticks']) and int(f['ticks'][t])==t
            if labels:
                j=int(f['truth_target']);g=bool(f['truth_grasp'][t,j]);y.append([g,g and f['truth_rise'][t,j]>=.025])
            else:
                ix=np.maximum(0,np.arange(t-19,t+1));q=f['q'][ix];p=f['prev'][ix];im=f['z'][t]
                assert im.shape==(2304,) and h.shape==(9,192)
                for k,v in [('image',im),('history',h),('proprio',observed(q,p)),('task',r['task_name']),('time',.05*t)]:inputs[k].append(v)
                source[key]=dict(tick=t,features_sha=__import__('hashlib').sha256(im.tobytes()+h.tobytes()+q.tobytes()+p.tobytes()).hexdigest())
        kept.append(dict(id=key,task=r['task_name'],mode=r['mode'],layout=r['init'],unseen=bool(r['meta']['heldout'])))
    meta=dict(rows=kept,excluded=missing,total=len(roster),source=source)
    return (np.asarray(y,dtype=np.int8) if labels else {k:np.asarray(v) for k,v in inputs.items()}),meta


def feature(d,p,meta=None,which=None):
    ix=np.arange(len(d['image'])) if which is None else np.asarray(which)
    if p=='image':return d['image'].astype('d'),{}
    if p=='emission':return d['history'][:,-1].astype('d'),{}
    if p=='proprio':return d['proprio'],{}
    if p=='task_time':
        names=sorted(set(d['task'][ix])) if meta is None else meta['names']
        return np.column_stack([*(d['task']==k for k in names),d['time'],d['time']**2]),dict(names=names)
    if p=='turn':
        h=d['history'].astype('d')
        std=h[ix].reshape(-1,192).std(0).clip(.03) if meta is None else np.asarray(meta['sd'])
        h=h/std
        v=h[:,-1]-h[:,-5];w=h[:,-5]-h[:,0]
        norm=lambda z:z/np.linalg.norm(z,axis=1,keepdims=True).clip(1e-8)
        return norm(v)-norm(w),dict(sd=std.tolist())
    raise ValueError(p)


def fit(x,y,lam):
    mu=x.mean(0);sd=x.std(0).clip(.001);x=(x-mu)/sd/np.sqrt(x.shape[1]);y=y.astype('d')*2-1
    n=len(y);n1=(y>0).sum();assert 0<n1<n
    w=np.where(y>0,.5/n1,.5/(n-n1));x0=w@x;y0=w@y
    a=(x-x0)*np.sqrt(w[:,None]);b=(y-y0)*np.sqrt(w)
    coef=a.T@np.linalg.solve(a@a.T+lam*np.eye(n),b)
    return dict(mean=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),bias=float(y0-x0@coef))


def pred(x,m):
    return ((x-m['mean'])/m['sd']/np.sqrt(x.shape[1]))@m['coef']+m['bias']


def auc(y,v):
    n=int(y.sum());m=len(y)-n
    return float((rankdata(v)[y.astype(bool)].sum()-n*(n+1)/2)/(n*m)) if n*m else None


def train(root,out):
    d,info=load(root,'source');y,gt=load(root,'source',True);assert info['rows']==gt['rows']
    lay=np.array([r['layout'] for r in info['rows']]);assert set(lay)=={22,28,31,46}
    models={};fold_results={}
    for j,label in enumerate(LABELS):
        cls=y[:,j];models[label]={};fold_results[label]={}
        for p in PROBES:
            oof={l:np.zeros(len(cls)) for l in LAM}
            for layout in sorted(set(lay)):
                tr=np.flatnonzero(lay!=layout);te=np.flatnonzero(lay==layout)
                xx,_=feature(d,p,which=tr)
                for l in LAM:oof[l][te]=pred(xx[te],fit(xx[tr],cls[tr],l))
            val={l:auc(cls,v) for l,v in oof.items()}
            lam=max(LAM,key=lambda v:(val[v],v));full,meta=feature(d,p)
            models[label][p]=dict(model=fit(full,cls,lam),projection=meta,lambda_selected=lam)
            fold_results[label][p]=dict(auroc={str(k):v for k,v in val.items()},validation_auroc=val[lam])
        models[label]['prevalence']=float(cls.mean())
    target=out/'weights.json';frozen=dict(protocol=digest(out/'protocol.json'),code=digest(Path(__file__)),source_obs=info,
        source_labels={label:int(y[:,j].sum()) for j,label in enumerate(LABELS)},fold_results=fold_results,models=models)
    if target.is_file():assert read(target)==frozen;return
    save(target,frozen);save(out/'weights_lock.json',dict(weights=digest(target),sealed_utc=datetime.now(timezone.utc).isoformat()))
    print('weights',digest(target),frozen['source_labels'])


def infer(root,out,split):
    assert split in ('old90','fresh54');w=read(out/'weights.json');assert read(out/'weights_lock.json')['weights']==digest(out/'weights.json')
    d,info=load(root,split);scores={}
    for label in LABELS:
        scores[label]={}
        for p in PROBES:
            m=w['models'][label][p];x,_=feature(d,p,meta=m['projection']);scores[label][p]=pred(x,m['model']).tolist()
        scores[label]['prevalence']=[w['models'][label]['prevalence']-.5]*len(info['rows'])
    target=out/(split+'_predictions.json');save(target,dict(scores=scores,sensors=info,weights=digest(out/'weights.json')))
    seal=out/(split+'_seal.json')
    if seal.exists():assert read(seal)['predictions']==digest(target)
    else:save(seal,dict(predictions=digest(target),created_utc=datetime.now(timezone.utc).isoformat(),uses_outcomes=False))


def sample(y,v,t):
    positive=int(y.sum());negative=len(y)-positive;predicted=v>0
    tp=int((predicted & y.astype(bool)).sum());tn=int((~predicted & ~y.astype(bool)).sum())
    numerator=denom=task_count=0
    for task in set(t):
        mask=t==task;n1=int(y[mask].sum());pairs=n1*(mask.sum()-n1)
        if pairs:
            numerator+=auc(y[mask],v[mask])*pairs;denom+=pairs;task_count+=1
    return dict(n=len(y),positive=positive,negative=negative,tp=tp,tn=tn,fp=negative-tn,fn=positive-tp,auroc=auc(y,v),
      balanced_accuracy=.5*(tp/positive+tn/negative) if positive*negative else None,
      within_task_pair_weighted_auroc=float(numerator/denom) if denom else None,informative_tasks=task_count,within_task_pos_neg_pairs=int(denom))


def cluster(y,vs,t):
    names=sorted(set(t));n=len(names);take=np.random.default_rng(291229).integers(n,size=(20000,n))
    counts=np.stack([(take==j).sum(1) for j in range(n)],1);pos=np.array([np.sum(y[t==k]) for k in names]);neg=np.array([np.sum(1-y[t==k]) for k in names])
    pp=counts@pos;nn=counts@neg;ok=pp*nn>0;counts=counts[ok];pp=pp[ok];nn=nn[ok];draws={};out={}
    for k,v in vs.items():
        U=np.zeros((n,n))
        for i,g in enumerate(names):
            v1=v[(t==g)&(y==1)]
            for j,h in enumerate(names):
                v0=v[(t==h)&(y==0)];delta=v1[:,None]-v0;U[i,j]=np.sum(delta>0)+.5*np.sum(delta==0)
        au=np.sum((counts@U)*counts,axis=1)/(pp*nn)
        tp=np.array([np.sum((t==g)&(y==1)&(v>0)) for g in names]);tn=np.array([np.sum((t==g)&(y==0)&(v<=0)) for g in names])
        ba=.5*((counts@tp)/pp+(counts@tn)/nn);draws[k]=au
        out[k]=dict(auroc_95=np.quantile(au,[.025,.975]).tolist(),balanced_accuracy_95=np.quantile(ba,[.025,.975]).tolist(),valid_resamples=len(au))
    for k,a in draws.items():out[k]['auroc_minus_image_95']=np.quantile(a-draws['image'],[.025,.975]).tolist()
    return out


def score(root,out,split):
    path=out/(split+'_predictions.json');assert read(out/(split+'_seal.json'))['predictions']==digest(path)
    p=read(path);y,obs=load(root,split,True);assert obs['rows']==p['sensors']['rows']
    rows=obs['rows'];t=np.array([r['task'] for r in rows]);modes=np.array([r['mode'] for r in rows]);unseen=np.asarray([r['unseen'] for r in rows])
    groups={'all':np.ones(len(t),bool),'represented':~unseen,'withheld':unseen}
    groups.update({k:(t==k) for k in set(t)});groups.update({k:(modes==k) for k in set(modes)})
    result={}
    for j,label in enumerate(LABELS):
        result[label]={}
        for key,mask in groups.items():
            vals={k:np.asarray(v)[mask] for k,v in p['scores'][label].items()};yy=y[mask,j];tt=t[mask]
            vals_summary={k:sample(yy,v,tt) for k,v in vals.items()}
            if key in ('all','represented','withheld') and 0<yy.sum()<len(yy):
                inter=cluster(yy,vals,tt)
                for k,x in vals_summary.items():x.update(inter[k])
            result[label][key]=vals_summary
    save(out/(split+'_scores.json'),dict(split=split,eligible=len(rows),total=obs['total'],excluded=obs['excluded'],
       weight_lock=digest(out/'weights_lock.json'),prospective_predictions=digest(path),result=result))
    for label in LABELS: print(label,{k:(v['positive'],v['n'],round(v['auroc'],3) if v['auroc'] is not None else None,
      round(v['balanced_accuracy'],3) if v['balanced_accuracy'] is not None else None) for k,v in result[label]['all'].items()})


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stage',choices=['train','infer','score']);p.add_argument('--split',choices=['old90','fresh54']);a=p.parse_args()
    out=a.root/'analysis/visibility'
    if a.stage=='train':train(a.root,out)
    elif a.stage=='infer':infer(a.root,out,a.split)
    else:score(a.root,out,a.split)
