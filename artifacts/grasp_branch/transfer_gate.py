"""Swap frozen gates between two mug recovery settings on the shared white-mug instruction."""
import argparse
import json
from pathlib import Path

import numpy as np
from data import load_history, read_manifest
from score import BranchScorer
from twin_gate import calibration, choose, uniform_tie


def measure(base, source_name, target_name):
    single = base / 'dataset'
    twin = base / 'identity'
    source = base if source_name == 'single' else twin
    target = single if target_name == 'single' else twin
    features = base / 'features' if target == single else twin / 'features'
    rows = [r for r in read_manifest(target / 'test.jsonl')
            if target == single or r['id'].endswith('_white')]
    ids = [r['id'] for r in rows]
    histories = [load_history(r, target, features, 'inertia') for r in rows]
    scores = {}
    choices = {}
    for name, method, model_dir in [('turn', 'geometry', 'models'), ('free', 'ranked', 'matched_ranking')]:
        stem = 'inertia_' + method + '_both'
        model = BranchScorer(source / model_dir / (stem + '.pt'))
        goal = model.meta['goals'][0] if source_name == 'single' else 'put the white mug on the plate'
        directory = 'scores' if method == 'geometry' else 'matched_ranking'
        val = read_manifest(source / directory / (stem + '_validation.jsonl'))
        threshold = calibration(val, .5)
        values = model.score_feature_batch(histories, [goal] * len(rows))
        scores[name] = dict(zip(ids, values))
        test = [dict(id=i, score=s) for i, s in zip(ids, values)]
        choices[name, 'online'] = [r['replan'] for r in choose(test, threshold)]
        top = sorted(ids, key=lambda i: (scores[name][i], uniform_tie(i)), reverse=True)[:len(ids)//2]
        choices[name, 'equal_calls'] = [i in top for i in ids]

    if target == single:
        # Both controllers use pre-decision visual XY on retries.
        trials = {r['id']:r for r in read_manifest(base/'vision-target/evaluation/analysis/paired_trials.jsonl')}
        outcomes = [(trials[i]['continue_success'], trials[i]['replan_success']) for i in ids]
    else:
        forks = [json.loads((twin/'visual'/(i.rsplit('_',1)[0]+'.json')).read_text())['success'] for i in ids]
        outcomes = [(y[0][0], y[1][0]) for y in forks]
    c,r = np.array(outcomes,dtype=int).T
    result = dict(source=source_name,target=target_name,trials=len(ids),continue_only=int(c.sum()),retry_all=int(r.sum()))
    for mode in ('online', 'equal_calls'):
        stats = {}; selected = {}
        for name in ('turn', 'free'):
            bits=np.array(choices[name,mode])
            selected[name]=np.where(bits,r,c)
            stats[name]=dict(calls=int(bits.sum()),placements=int(selected[name].sum()))
        d=selected['turn']-selected['free']
        groups=np.array([s['group'] for s in rows])
        g=np.array([d[groups==k].mean() for k in np.unique(groups)])
        draws=np.random.default_rng(1225).choice(g,(10000,len(g))).mean(1)
        stats['paired_difference_pp']=(100*np.array([g.mean(),*np.quantile(draws,[.025,.975])])).round(1).tolist()
        result[mode]=stats
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    results=[measure(a.base,s,t) for s,t in [('single','twin'),('twin','single'),('single','single'),('twin','twin')]]
    a.out.write_text(json.dumps(results,indent=2))
