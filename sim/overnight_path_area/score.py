"""Read native endpoints only after disjoint decisions for that cohort are sealed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from geometry import read,save,sha


def compare(values,baseline,groups):
    delta=values-baseline
    by_task={g:float(np.mean(delta[groups==g])) for g in sorted(set(groups))}
    a=np.array(list(by_task.values()))
    boot=np.random.default_rng(3193).choice(a,(10000,len(a)),replace=True).mean(1)
    return dict(n=len(delta),tasks=len(a),goal_change=float(delta.sum()),task_delta=float(a.mean()),
                task_interval=np.quantile(boot,[.025,.975]).tolist(),per_task=by_task)


def run(root,part,goals_file,rows_file):
    src=part=='source';lock=read(root/('fit_lock.json' if src else 'fresh_lock.json'))
    pred=root/(part+'_decisions.json');assert lock['decisions']==sha(pred)
    decisions=read(pred);rows=read(rows_file);goals=read(goals_file)
    assert len(rows)==len(decisions['ids']) and [r['id'] for r in rows]==decisions['ids']
    if not src:
        cases={c['id']:c for c in (json.loads(line) for line in (rows_file.parent/'cases.jsonl').read_text().splitlines())}
        assert set(cases)=={r['id'] for r in rows}
        rows=[dict(r,task=cases[r['id']]['task_name'],mode=cases[r['id']]['mode'],heldout=cases[r['id']]['heldout']) for r in rows]
    start=60 if src else 0;rows=rows[start:];ids=[r['id'] for r in rows]
    assert len(rows)==(180 if src else 90)
    v=np.asarray([[goals[i][k] for k in ('carry','decision')] for i in ids],dtype=int)
    assert np.isin(v,(0,1)).all();task=np.array([r['task'] for r in rows]);held=np.array([bool(r['heldout']) for r in rows])
    cells=np.array([r['task']+'|'+r['mode'] for r in rows])
    policy={};table={};pairs={}
    for group,mask in [('all',np.ones(len(v),bool)),('familiar',~held),('excluded',held)]:
        if not mask.any():continue
        a=v[mask,0];b=v[mask,1];g=task[mask]
        table[group]=dict(n=len(a),tasks=len(set(g)),carry=int(a.sum()),recovery=int(b.sum()),
            oracle=int(np.maximum(a,b).sum()),discordant=int((a!=b).sum()),models={})
        results=table[group]['models'];pairs[group]={}
        for model,stored in decisions['models'].items():
            results[model]={}
            for gate in ('positive','source_median'):
                calls=np.asarray(stored[gate][start:])[mask];assert calls.dtype==bool
                value=np.where(calls,b,a);policy[group,model,gate]=value
                rate=calls.mean();random=a+rate*(b-a);strat=a.astype(float)
                for z in set(g):
                    ix=g==z;strat[ix]+=calls[ix].mean()*(b[ix]-a[ix])
                conditioned=a.astype(float);cg=cells[mask]
                for z in set(cg):
                    ix=cg==z;conditioned[ix]+=calls[ix].mean()*(b[ix]-a[ix])
                individual={}
                for i,s in enumerate((11,22,33)):
                    score=np.asarray(stored['seed_predictions'][i][start:])[mask]
                    p=score>(0 if gate=='positive' else stored['seed_medians'][i])
                    individual[str(s)]=dict(calls=int(p.sum()),goals=int(np.where(p,b,a).sum()))
                results[model][gate]=dict(goals=int(value.sum()),calls=int(calls.sum()),gains=int(((value>a)).sum()),
                    losses=int((value<a).sum()),uniform_exact_call_expected_goals=float(random.sum()),
                    within_task_exact_call_expected_goals=float(strat.sum()),vs_carry=compare(value,a,g),
                    within_instruction_perturbation_expected_goals=float(conditioned.sum()),
                    vs_instruction_perturbation_matched=compare(value,conditioned,g),
                    vs_matched_uniform=compare(value,random,g),vs_within_task_uniform=compare(value,strat,g),per_seed=individual)
        for kind in ('frozen','adapted'):
            for left,right in [('area','ordered'),('chord_area','chord'),('area','turn'),('area','current'),('chord_area','ordered')]:
                key=kind+'_'+left+'_vs_'+right;pairs[group][key]={}
                for cutoff in ('positive','source_median'):
                    q,w=[policy[group,kind+'_'+n,cutoff] for n in (left,right)]
                    pairs[group][key][cutoff]=dict(**compare(q,w,g),wins=int((q>w).sum()),losses=int((q<w).sum()))
    result=dict(cohort='Historical reuse' if src else 'Fresh sensor and outcome cohort',lock=sha(root/('fit_lock.json' if src else 'fresh_lock.json')),
        physical_goal_file=sha(goals_file),sensor_order_file=sha(rows_file),regions=table,contrasts=pairs)
    save(root/(part+'_results.json'),result)
    if not src:
        assert (root/'source_results.json').exists()
        save(root/'verified.json',{name:sha(root/name) for name in ('protocol.json','fit_lock.json','fresh_lock.json','source_results.json',
             'fresh_results.json','algebra.json','source_decisions.json','fresh_decisions.json','source_emissions.json','fresh_emissions.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('part',choices=('source','fresh'))
    p.add_argument('goals',type=Path);p.add_argument('rows',type=Path);a=p.parse_args();run(a.root,a.part,a.goals,a.rows)
