"""Audit every received command, physical prefix and task-paired endpoint on two new layouts."""
import argparse
from collections import Counter,defaultdict
import json

import numpy as np

from mature_repeat import OUT,CORE,SWAP,read
from prefix_audit import before
from protocol import digest,record
from whole_grade import trace,comparison,profile


def exact_task_test(deltas):
    # The null flips the direction of a complete task's treatment contrast on both layouts together.
    magnitude=[abs(v)for v in deltas.values() if v]
    dist=Counter({0:1})
    for value in magnitude:
        updated=Counter()
        for old,count in dist.items():
            updated[old+value]+=count;updated[old-value]+=count
        dist=updated
    observed=sum(deltas.values())
    return dict(instructions=len(deltas),task_gains=sum(v>0 for v in deltas.values()),task_losses=sum(v<0 for v in deltas.values()),
          total_goal_difference=observed,task_squared_disagreement=sum(v*v for v in deltas.values()),
          task_weight_histogram=dict(Counter(magnitude)),signed_task_totals=dict(sorted(deltas.items())),
          null_assignments=2**len(magnitude),exact_two_sided_p=sum(v for x,v in dist.items() if abs(x)>=abs(observed))/2**len(magnitude))


def grade(core_only=False):
    core=read(OUT/'roster.json');layouts=read(OUT/'layouts.json')['layouts']
    mapping={r['case']['id']:r for r in core if r['tag']=='fixed10'}
    groups={n:{} for n in (*CORE,SWAP)};paths={};receipts={};audit={}
    for stage,rostername in [('native','roster.json'),('swap','swap_roster.json')]:
        if core_only and stage=='swap':continue
        where=OUT/stage;logs=where/'transport.jsonl'
        if not logs.exists():continue
        jobs=read(OUT/rostername);wire={r['name']:r for r in (json.loads(l) for l in logs.read_text().splitlines())}
        lock=digest(where/'deployment_lock.json')
        receipts[stage]=dict(lock=lock,wire=digest(logs),registered=len(jobs))
        for r in jobs:
            case=r['case']['id'];tag=r['tag'];key=f'{tag}/{case}.npz'
            if key not in wire:continue
            p=where/key;value=trace(p,r,lock)
            assert value['pub']==wire[key]['sha'] and p.stat().st_size==wire[key]['size']
            paths[tag,case]=p;groups[tag][case]=value
        assert len(wire)==sum(len(v)for k,v in groups.items()if (k==SWAP)==(stage=='swap'))
    core_wave=swap_wave=0
    for wave in range(1,6):
        applicable={k for k,r in mapping.items() if r['wave']<=wave}
        if all(applicable<=groups[n].keys() for n in CORE):core_wave=wave
        if all(applicable<=groups[n].keys() for n in (*CORE,SWAP)):swap_wave=wave
    completed={k:len(v)for k,v in groups.items()}
    defined=[('true_turn','fixed10'),('true_turn','masked_turn'),('true_direct','masked_direct'),
             ('true_turn','true_direct'),('masked_turn','fixed10'),('true_direct','fixed10'),('true_turn',SWAP)]
    comparisons={}
    for left,right in defined:
        maxwave=swap_wave if right==SWAP else core_wave
        keys=[k for k,r in mapping.items() if r['wave']<=maxwave]
        if not keys:continue
        x,y=groups[left],groups[right];rows={}
        for k in keys:
            with np.load(paths[left,k])as a,np.load(paths[right,k])as b:
                rows[k]=before(a,b)
        audit[left+'_vs_'+right]=rows
        strata={'all':keys,'familiar':[k for k in keys if mapping[k]['case']['suite']!='10'],
                'long':[k for k in keys if mapping[k]['case']['suite']=='10']}
        for layout in layouts:
            strata['layout_'+str(layout)]=[k for k in keys if mapping[k]['case']['init']==layout]
        comparisons[left+'_vs_'+right]={}
        for label,ids in strata.items():
            if not ids:continue
            delta=defaultdict(int)
            for k in ids:
                delta[k.split('_i')[0]]+=x[k]['goal']-y[k]['goal']
            item=comparison(x,y,ids);item['exact_test']=exact_task_test(delta)
            item['verified_prefix']=dict(strict=sum(rows[k]['exact'] for k in ids),commands_and_plans=sum(rows[k]['control_exact']for k in ids),
                 distinct_schedules=sum(rows[k]['boundary_diverged']for k in ids))
            comparisons[left+'_vs_'+right][label]=item
    arms={}
    for tag,g in groups.items():
        ids=[k for k,r in mapping.items()if r['wave']<=(swap_wave if tag==SWAP else core_wave)]
        if not ids:continue
        population={'all':ids,'familiar':[k for k in ids if not k.startswith('10_')],'long':[k for k in ids if k.startswith('10_')]}
        population.update({f'layout_{i}':[k for k in ids if mapping[k]['case']['init']==i]for i in layouts})
        arms[tag]={k:profile([g[i]for i in v])for k,v in population.items()if v}
    matched=[k for k,r in mapping.items() if r['wave']<=core_wave]
    all_equal=sum(len({tuple(groups[tag][k]['start'])for tag in CORE})==1 for k in matched)
    mark='core_' if core_only else ''
    if core_only:assert core_wave==5 and sum(completed.values())==400
    record(OUT/(mark+'prefix.json'),audit)
    record(OUT/(mark+'summary.json'),dict(registration=digest(OUT/'registration.json'),layouts=layouts,physical_counts=completed,
          core_registered=400,swap_registered=80,matched_core_starts=len(matched),core_wave=core_wave,swap_wave=swap_wave,
          all_five_reset_exact=all_equal,arms=arms,contrasts=comparisons))
    enrolled=CORE if core_only else (*CORE,SWAP)
    record(OUT/(mark+'verified.json'),dict(fully_complete=all(completed[n]==80 for n in enrolled),registered_physical_paths=80*len(enrolled),
         physical_counts=completed,core_balanced_waves=core_wave,swap_balanced_waves=swap_wave,
         physical_steps=sum(v['steps']for g in groups.values()for v in g.values()),paid_plans=sum(v['calls']for g in groups.values()for v in g.values()),
         verified_native_logs=receipts,summary=digest(OUT/(mark+'summary.json')),prefix=digest(OUT/(mark+'prefix.json')),registration=digest(OUT/'registration.json')))
    print(OUT/(mark+'verified.json'),completed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core-only',action='store_true');grade(p.parse_args().core_only)
