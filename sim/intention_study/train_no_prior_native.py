"""Independently check the actual paired autonomous trials on the archive."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def score(root):
    native=root/'native'
    read=lambda name: json.loads((native/name).read_text())
    digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt=read('no_prior/verified.json')
    assert receipt['total']==96 and receipt['manifest_sha256']==digest(native/'no_prior.manifest.json')
    assert receipt['roster_sha256']==digest(native/'no_prior/roster.json')
    registry=read('no_prior/roster.json')
    manifest=read('no_prior.manifest.json')
    weights=json.loads((root/'no_prior/selected.json').read_text())['weights']
    values={};initial=defaultdict(set)
    for variant in registry['variants']:
        mode,seed,tag=variant['condition'],variant['seed'],variant['tag']
        for cid in variant['cases']:
            p=native/'trials'/tag/(cid+'.npz')
            assert digest(p)==manifest[tag][cid]
            with np.load(p) as d:
                assert str(d['checkpoint'])==weights[f'{mode}_{seed}'],p
                assert str(d['id'])==cid and str(d['tag'])==tag,p
                assert np.array_equal(np.asarray(d['launch']),np.arange(0,int(d['steps']),10)),p
                initial[cid].add(str(d['initial']))
                values[mode,seed,cid]=int(d['goal'])
    assert len(values)==96 and all(len(s)==1 for s in initial.values())
    byseed={};per_task=defaultdict(list);subsets=defaultdict(lambda:np.zeros(2,dtype=int));wins=losses=0
    for seed in (11,22,33):
        pair=np.array([[values[m,seed,c['id']] for m in ('normal','removed')] for c in registry['cases']])
        difference=pair[:,1]-pair[:,0]
        wins+=int((difference>0).sum());losses+=int((difference<0).sum())
        byseed[seed]=pair.sum(0).tolist()
        for c,ds,line in zip(registry['cases'],difference,pair):
            per_task[c['suite'],c['task']].append(ds);subsets[c['suite']]+=line
    t=np.array([np.mean(v) for v in per_task.values()])
    rng=np.random.default_rng(14);boot=t[rng.integers(0,len(t),(20000,len(t)))].mean(1)
    tasks=sorted(per_task)
    pair_table=np.asarray([[np.mean([values['removed',seed,c['id']]-values['normal',seed,c['id']] for c in registry['cases'] if (c['suite'],c['task'])==t]) for t in tasks] for seed in (11,22,33)])
    rng=np.random.default_rng(20270101)
    seed_index=rng.integers(3,size=(10000,3))
    task_index=rng.integers(len(tasks),size=(10000,len(tasks)))
    joint=pair_table[seed_index[:,:,None],task_index[:,None,:]].mean((1,2))
    return dict(paired_task_seed_ci95=np.quantile(joint,[.025,.975]).tolist(),total=96,starts=16,instructions=8,training_seeds=3,arm_order=['normal','removed'],
                goals=np.sum(list(byseed.values()),axis=0).tolist(),by_seed=byseed,by_suite={k:v.tolist() for k,v in subsets.items()},
                paired_removal_gains=wins,paired_removal_losses=losses,removed_minus_normal=float(t.mean()),
                paired_instruction_ci95=np.quantile(boot,[.025,.975]).tolist(),
                initial_states_matched=16,strict_periodic_queries=True,weights_and_private_tape_digests_verified=True)
