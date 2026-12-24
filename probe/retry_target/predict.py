"""Fit camera-to-retry calibration on train rows and freeze target choices before replay."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from retry_localize import RetryTarget
except ImportError:
    from localize import RetryTarget


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load(args, model, split):
    rows=read(args.dataset/(split+'.jsonl'))
    result=[]
    for row in rows:
        with np.load(args.dataset/row['path']) as z:
            q=z['proprio'].astype(float);rgb=z['rgb']
        xy,conf=model.estimate(rgb)
        early=np.median(xy[:5],axis=0)
        late=np.median(xy[-5:],axis=0)
        visible=xy[np.argsort(conf)[-5:]].mean(0)
        base=np.r_[early,late,visible,np.median(xy,axis=0),xy.std(0),q[0,:3],q[-1,:3],q[-1,-2:]]
        result.append((row, dict(early=early,late=late,visible=visible,hand=q[-1,:2],design=base)))
    return result


def metrics(trials, estimates):
    true=np.array([r['retry_xy'] for r,_ in trials])
    errors=np.linalg.norm(estimates-true,axis=1)*1000
    useful=np.array([r['replan_success']>r['continue_success'] for r,_ in trials])
    return dict(all_p50_mm=float(np.median(errors)),all_p90_mm=float(np.quantile(errors,.9)),
                useful_p50_mm=float(np.median(errors[useful])) if useful.any() else None,
                useful_p90_mm=float(np.quantile(errors[useful],.9)) if useful.any() else None,
                useful_n=int(useful.sum()))


def get(x,key):
    return np.stack([d[key] for _,d in x])


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'lock.json').exists():
        raise RuntimeError('Visual retry target predictions are already locked')
    model=RetryTarget(args.weights)
    while True:
        ready=all((args.dataset/(s+'.jsonl')).exists() and len(read(args.dataset/(s+'.jsonl')))==n
                  for s,n in [('train',240),('validation',64),('test',96)])
        if ready:break
        time.sleep(8)
    tr=load(args,model,'train');val=load(args,model,'validation')
    assert set(r['group'] for r,_ in tr).isdisjoint(r['group'] for r,_ in val)
    target=np.array([r['retry_xy'] for r,_ in tr])
    regressors={}
    estimates={k:get(val,k) for k in ['early','late','visible','hand']}
    for alpha in [10.,100.]:
        m=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        m.fit(get(tr,'design'),target-get(tr,'early'))
        regressors[f'residual{alpha:.0f}']=m
        estimates[f'residual{alpha:.0f}']=get(val,'early')+m.predict(get(val,'design'))
    scores={k:metrics(val,v) for k,v in estimates.items()}
    key=min([k for k in scores if k!='hand'],key=lambda k:scores[k]['useful_p50_mm'])
    write(args.out/'validation.json',dict(methods=scores,selected=key))
    test=load(args,model,'test')
    assert not {'retry_xy','replan_success','continue_success'}.intersection(test[0][0])
    est=get(test,key) if key not in regressors else get(test,'early')+regressors[key].predict(get(test,'design'))
    body=''.join(json.dumps(dict(id=row['id'],replan=True,retry_xy=xy.tolist()))+'\n' for (row,_),xy in zip(test,est))
    (args.out/'choices.jsonl').write_text(body)
    write(args.out/'lock.json',dict(selection=key,train=240,validation=64,prospective=96,
                                   model_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                                   choices_sha256=hashlib.sha256(body.encode()).hexdigest()))
    print('locked',key,scores[key],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path)
    main(p.parse_args())
