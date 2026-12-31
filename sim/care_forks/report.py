"""Score physically executed branches, clustered by instruction across repeated states."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from study import ROOT,ARMS,record,digest
from predict import METHODS,MENUS,data

def interval(values,groups):
    uniq,idx=np.unique(groups,return_inverse=True)
    if len(uniq)<2:return None
    num=np.bincount(idx,weights=values);den=np.bincount(idx)
    rng=np.random.default_rng(3671);draws=rng.integers(len(uniq),size=(5000,len(uniq)))
    vals=num[draws].sum(1)/den[draws].sum(1)
    return np.round(np.percentile(vals,[2.5,97.5]),4).tolist()

def contrast(chosen,reference,groups):
    delta=chosen-reference
    return dict(goals=int(chosen.sum()),reference=int(reference.sum()),gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                mean=float(delta.mean()),task_bootstrap95=interval(delta,groups))

def performance(d,y,calls,steps,scores):
    N=len(y);indices=np.arange(N)
    groups=np.array([s+'_'+str(t)for s,t in zip(d['suite'],d['task'])])
    stats={'n':N,'unique_instructions':len(set(groups)),'unique_resets':len(set(d['scene'])),'unique_reset_ticks':len(set(zip(d['scene'],d['fork'])))}
    event=np.ptp(y,axis=1)
    stats['any_different_terminal']=int(event.sum())
    stats['opportunity_signs']={label:dict(some_action_rescues=int((y[:,menu].max(1)>y[:,0]).sum()),some_action_spoils=int((y[:,menu].min(1)<y[:,0]).sum()))for label,menu in MENUS.items()}
    stats['constant_controls']={a:dict(**contrast(y[:,k],y[:,0],groups),calls=int(calls[:,k].sum()),steps=int(steps[:,k].sum())) for k,a in enumerate(ARMS)}
    stats['slow_vs_hold']=contrast(y[:,1],y[:,3],groups)
    stats['hold_refresh_vs_hold']=contrast(y[:,2],y[:,3],groups)
    stats['hold_refresh_vs_timed_refresh']=contrast(y[:,2],y[:,4],groups)
    stats['oracle']={name:int(y[:,menu].max(axis=1).sum())for name,menu in MENUS.items()}
    stats['predictors']={}
    for name in METHODS:
        vals=scores[name];sensitivity=vals[:,-1]
        item={'any_change_auc':float(roc_auc_score(event,sensitivity))if len(set(event))>1 else None,'menus':{}}
        for key,menu in MENUS.items():
            policy=np.array(menu)[np.argmax(vals[:,menu],axis=1)]
            const=np.array(menu)[np.argmax(scores['constant'][:,menu],axis=1)]
            chosen=y[indices,policy];ref=y[indices,const]
            can_help=y[:,menu].max(1)>y[:,0]
            confidence=vals[:,menu].max(1)
            help_auc=float(roc_auc_score(can_help,confidence))if len(set(can_help))>1 else None
            item['menus'][key]=dict(**contrast(chosen,ref,groups),calls=int(calls[indices,policy].sum()),steps=int(steps[indices,policy].sum()),
                selected={ARMS[k]:int((policy==k).sum())for k in menu},any_rescue_auc=help_auc,delta_vs_time=contrast(chosen,y[indices,np.array(menu)[np.argmax(scores['task_time'][:,menu],axis=1)]],groups))
        item['predict_slow_benefit']={}
        for k in (1,2,3,4,5):
            delta=y[:,k]-y[:,0];active=delta!=0;both=len(set(delta[active]))==2
            item['predict_slow_benefit'][ARMS[k]]=dict(changes=int(active.sum()),auroc_given_actual_change=float(roc_auc_score(delta[active]>0,vals[active,k]))if both else None,
              brier_for_any_change=float(np.mean((np.clip(sensitivity,0,1)-event)**2)))
        stats['predictors'][name]=item
    return stats

def summarize(split):
    d,y=data(split);names={'fit':'source_cv','validation':'validation_predictions','test':'test_predictions'}
    with np.load(ROOT/'fits'/(names[split]+'.npz'))as z:
        idx={k:i for i,k in enumerate(z['ids'])}
        inds=[idx[x]for x in d['id']]
        scores={m:z[m][inds]for m in METHODS}
    with np.load(ROOT/split/'release/rewards.npz')as z:calls=z['calls'];steps=z['steps']
    keys=list(zip(d['scene'],d['fork']));first=np.array([i==keys.index(k)for i,k in enumerate(keys)])
    slices={'all':np.ones(len(y),bool),'unique_reset_ticks':first}
    slices.update({str(v):d['exposure']==v for v in np.unique(d['exposure'])});slices.update({str(v):d['stratum']==v for v in np.unique(d['stratum'])})
    return {k:performance({q:v[t]for q,v in d.items()},y[t],calls[t],steps[t],{q:v[t]for q,v in scores.items()})for k,t in slices.items()if t.any()}

if __name__=='__main__':
    assert (ROOT/'fits/decision_lock.json').is_file()
    raw={s:json.loads((ROOT/s/'release/verified.json').read_text())for s in ('fit','validation','test')}
    result={s:summarize(s)for s in raw}
    result.update(denominators=raw,source_lock=digest(ROOT/'fits/lock.json'),decision_lock=digest(ROOT/'fits/decision_lock.json'))
    record(ROOT/'summary.json',result)
