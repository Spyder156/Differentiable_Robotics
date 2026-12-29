"""Verify receipts and report task-paired clock benefits and demonstrated gripper-alignment denominators."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def boot(diff,task):
    unique=np.unique(task)
    means=np.stack([diff[task==i].mean(0) for i in unique])
    r=np.random.default_rng(429171)
    samp=means[r.integers(len(unique),size=(5000,len(unique)))].mean(1)
    return dict(tasks=len(unique),difference=float(means.mean()),interval=np.quantile(samp,[.025,.975]).tolist())


def collect(h,regime):
    directory=h/'matched_dual_actor'/regime
    val_base=h/'overnight_physics/dualview/ordered/source'
    design=json.loads((val_base/'design.json').read_text())['splits']
    pointer=0;events={}
    for s in ('train','validation'):
        for r in design[s]:
            with np.load(val_base/'data/ordered/episodes'/r['file']) as ex:
                size=len(ex['a'])
                if s=='validation':
                    jaw=ex['a'][:,6]
                    for t in range(0,size-19,20):
                        ev=np.flatnonzero(jaw[t+1:t+20]!=jaw[t:t+19])+1
                        events[pointer+t]=ev.tolist()
            pointer+=size
    stat={};arms=('fixed','direct','turn')
    shared={}
    for seed in (11,22,33):
        base=directory/'models'
        if not all((base/f'{m}_{seed}.json').exists() for m in arms):continue
        receipts={m:json.loads((base/f'{m}_{seed}.json').read_text()) for m in arms}
        assert len({x['schedule']for x in receipts.values()})==len({x['initial']for x in receipts.values()})==1
        for m in arms:assert receipts[m]['sha256']==sha(base/f'{m}_{seed}.pt')
        shared[seed]={'schedule_sha256':receipts['fixed']['schedule'],'initial_parameters_sha256':receipts['fixed']['initial']}
    for m in arms:
        samples=[];grad={}
        for s in shared:
            d=directory/'credit_audit'/f'{m}_{s}.npz'
            if not d.exists():continue
            summary=json.loads(d.with_suffix('.json').read_text())
            assert sha(d)==summary['arrays_sha256']
            grad[s]=summary['gradient']
            with np.load(d) as f:
                c=f['cost'];k=f['split'];task=f['task'];frame=f['frame'];p=f['block'];e=f['episode_start'];n=len(k)
                for i in range(n):
                    key=(task==task[i])&(p==p[i])&(e!=e[i]);event=events[int(frame[i])]
                    oracle_score=c[i].min();own=c[i,k[i]-5];fixed=c[i,5]
                    exemplar=c[i,k[key]-5].mean() if key.any() else np.nan
                    near=lambda j:int(any(abs(int(j)-ea)<=2 for ea in event))
                    matched_event=np.mean([near(kk) for kk in k[key]]) if key.any() else np.nan
                    samples.append([s,task[i],frame[i],k[i],len(event),near(k[i]),near(10),matched_event,
                                    own,fixed,exemplar,oracle_score])
        if not samples:continue
        a=np.array(samples);domain=(a[:,4]>0)
        e=a[domain];peer=a[np.isfinite(a[:,10])];ec=e[np.isfinite(e[:,7])]
        stat[m]=dict(seeds=len(np.unique(a[:,0])),blocks=len(np.unique(a[:,2])),gripper_switch_blocks=len(np.unique(e[:,2])),
            event_fraction_within_two=float(e[:,5].mean()),fixed_event_fraction_within_two=float(e[:,6].mean()),
            event_own_minus_fixed=boot(e[:,5]-e[:,6],e[:,1]),
            matched_event_n=len(np.unique(ec[:,2])),event_own_minus_matched=boot(ec[:,5]-ec[:,7],ec[:,1]),
            plan_cost_own_minus_fixed=boot(a[:,8]-a[:,9],a[:,1]),matched_peer_blocks=len(np.unique(peer[:,2])),
            plan_cost_own_minus_matched=boot(peer[:,8]-peer[:,10],peer[:,1]),gate_gradient=grad)
    result=dict(checkpoints=shared,arms=stat,source_sensor_protocol='Two real frozen ordered-INERTIA cameras, 17x32 each.',
        event_definition='Held-out 20-frame demonstration blocks with >=1 expert sign switch after the first tick. Every model has exactly one adjustable second plan per block. Hit if <=2 demonstration ticks from any switch. Physical grasp is not labeled.',
        interval='Bootstrap over held-out task identities, retaining all seeds and windows within task. Eligible task counts may differ for gripper events.')
    p=directory/'findings.json';p.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);p.add_argument('--mature',action='store_true');a=p.parse_args()
    collect(a.hdd,'mature' if a.mature else '')
