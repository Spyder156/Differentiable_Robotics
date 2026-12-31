"""Locate the first divergence in robot motion, measured grasp and task predicates."""
import argparse
import json
import numpy as np
from study import ROOT,ARMS,digest,record
from report import interval

def first(a,b,f,end):
    a=np.asarray(a);b=np.asarray(b);n=min(len(a),len(b),end+1)
    if n<=f:return None
    delta=(a[f:n]!=b[f:n]).reshape(n-f,-1).any(1)
    return int(np.flatnonzero(delta)[0])if delta.any()else None

def case(split,c):
    f=int(c['fork']);jpres=[];plans=[]
    for name in ARMS:
        with np.load(ROOT/split/'branches'/(c['id']+'_'+name+'.npz'))as z:
            tar=z['targets'];g=z['grasp'][:,tar];h=z['rise'][:,tar]
            jpres.append(dict(a=z['a'],q=z['q'],clauses=z['clauses'],contact=g.any(1),lift=(g&(h>=.025)).any(1),front=z['front_hash'],wrist=z['wrist_hash']))
            plans.append(z['held'] if f>=0 else None)
    if f<0:return None
    groups=[];base=jpres[0];end=f+80
    for name,y in zip(ARMS,jpres):
        n=min(len(base['q']),len(y['q']));t4=min(f+4,n-1);t20=min(f+20,n-1)
        groups.append(dict(arm=name,goal=c['goals'][ARMS.index(name)],first_arm=first(base['a'][:,:6],y['a'][:,:6],f,end),
              first_jaw=first(base['a'][:,6],y['a'][:,6],f,end),first_target_grasp=first(base['contact'],y['contact'],f,end),
              first_held_lift=first(base['lift'],y['lift'],f,end),first_goal_predicate=first(base['clauses'],y['clauses'],f,end),
              dxyz_mm_4=float(1000*np.linalg.norm(y['q'][t4,:3]-base['q'][t4,:3])),
              dxyz_mm_20=float(1000*np.linalg.norm(y['q'][t20,:3]-base['q'][t20,:3])),
              base_held_at_fork=bool(base['contact'][f]),base_lift_at_fork=bool(base['lift'][f]),
              held_lift_post_fork=bool(y['lift'][f:].any())))
    return dict(id=c['id'],suite=c['suite'],task=c['task'],scene=c['scene'],fork=f,stratum=c['stratum'],arms=groups)

def score(split):
    rows=[c for c in json.loads((ROOT/split/'release/cases.json').read_text())if c['strict']]
    stats=[case(split,c)for c in rows];y=np.array([c['goals']for c in rows]);g=np.array([d['suite']+str(d['task'])for d in rows])
    interact=y[:,2]-y[:,3]-y[:,4]+y[:,0];agg={}
    for j,arm in enumerate(ARMS):
        delta=y[:,j]-y[:,0];lists={}
        for title,eligible in [('all',np.ones(len(y),bool)),('rescued',delta>0),('spoiled',delta<0),('tied',delta==0)]:
            batch=[s['arms'][j]for s,v in zip(stats,eligible)if v]
            lists[title]=dict(n=len(batch))
            for k in ['first_arm','first_jaw','first_target_grasp','first_held_lift','first_goal_predicate']:
                v=[r[k]for r in batch if r[k]is not None];lists[title][k]=dict(differed_by_80=len(v),median_first_offset=float(np.median(v))if v else None)
            for k in ['dxyz_mm_4','dxyz_mm_20']:lists[title][k]=float(np.median([r[k]for r in batch]))if batch else None
            lists[title]['held_lifts']=sum(r['held_lift_post_fork']for r in batch)
        agg[arm]=lists
    return dict(strict=len(rows),hold_by_refresh_interaction=float(interact.mean()),hold_by_refresh_task_ci=interval(interact,g),
        effect_formula='G(hold then refresh)-G(hold)-G(normal then refresh)+G(normal). Positive means joint beats the additive outcome contrast.',
        per_arm=agg,cases=stats)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('fit','validation','test'));s=p.parse_args().split
    assert (ROOT/s/'release/verified.json').is_file()
    record(ROOT/s/'release/dynamics.json',score(s))
