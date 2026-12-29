"""Recheck original plans, actuators, reset observations and endpoint samples."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import numpy as np
from common import read, save, digest, paired


def array_digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def clock_record(p, other=False):
    with np.load(p) as z:
        plans=z['plans'];cuts=z['cuts'];action=z['action'];steps=len(action)
        q=np.searchsorted(cuts,np.arange(steps),side='right')-1
        assert int(cuts[0])==0 and np.array_equal(action,plans[q,np.arange(steps)-cuts[q]])
        assert bool(z['success'])==bool(z['history'][-1].all()) and steps==int(z['steps'])
        sensors=z['initial_sensors'].tolist() if 'initial_sensors' in z else [str(z['frame'])]
        return dict(suite=str(z['suite']),task=int(z['task']),init=int(z['init']),condition=str(z['condition']),
                    task_group=f"{z['suite']}_{z['task']}",start=str(z['initial']),sensors=sensors,
                    first_plan=array_digest(plans[0]),goal=int(z['success']),calls=len(cuts),steps=steps)


def case_key(r):
    return (r['suite'],r['task'],r['init'],r['condition'])


def summarize_arms(group,reference):
    source=group[reference];keys=sorted(source)
    out={}
    for name,arm in group.items():
        assert set(arm)==set(source)
        matched=[k for k in keys if arm[k]['start']==source[k]['start'] and arm[k]['sensors']==source[k]['sensors']]
        first_plan_equal=sum(arm[k]['first_plan']==source[k]['first_plan'] for k in matched)
        assert len(matched)==len(keys)
        v=paired([arm[k]['goal'] for k in keys],[source[k]['goal'] for k in keys],[source[k]['task_group'] for k in keys])
        v.update(first_plan_equal=first_plan_equal,matched_reset=len(matched),calls=sum(r['calls'] for r in arm.values()),steps=sum(r['steps'] for r in arm.values()))
        v['calls_per_100']=100*v['calls']/v['steps']
        out[name]=v
    return out


def subset(groups,keep):
    return {m:{k:r for k,r in rows.items() if keep(r)} for m,rows in groups.items()}


def load_groups(base,methods):
    return {m:{case_key(r):r for p in sorted((base/m).glob('*.npz')) for r in [clock_record(p)]} for m in methods}


def cross_actors(ot,official):
    groups={}
    for name in ('turn_11_turn','turn_22_turn','turn_33_turn','stock_11_stock','stock_22_stock','stock_33_stock'):
        arm=[]
        for p in sorted((ot/'joint/strong_native'/name).glob('*.npz')):
            with np.load(p) as z:
                k=(str(z['suite']),int(z['task']),int(z['init']),'clean')
                if k not in official:continue
                pi=official[k];start=z['start'].tolist()
                assert start[1:]==pi['sensors'], (k,name)
                cuts=z['launch'].astype(int);plans=z['proposal'];a=z['a'];ix=np.searchsorted(cuts,np.arange(len(a)),side='right')-1
                assert np.array_equal(a,plans[ix,np.arange(len(a))-cuts[ix]])
                arm.append((pi['task_group'],int(z['success']),pi['goal'],len(cuts),len(a),pi['calls'],pi['steps']))
        assert len(arm)==36
        groups[name]=dict(**paired([r[1] for r in arm],[r[2] for r in arm],[r[0] for r in arm]),actor_calls=sum(r[3] for r in arm),actor_steps=sum(r[4] for r in arm),
                          vla_calls=sum(r[5] for r in arm),vla_steps=sum(r[6] for r in arm))
    return groups


def continuity(h):
    methods=('fixed6','geo','adaptive_geometry','trained_direct')
    out={}
    for key,base in [('continuity_long',h/'continuity_foundation'),('continuity_middle',h/'continuity_medium')]:
        groups={m:{} for m in methods}
        for p in (base/'live').glob('*.npz'):
            name=next((m for m in methods if p.name.endswith('_'+m+'.npz')),None)
            if name is None:continue
            r=clock_record(p,True);groups[name][case_key(r)]=r
        for label,check in [('long',lambda r:r['suite']=='10' and r['condition']=='clean'),('shift',lambda r:r['condition']=='shift'),('screened90',lambda r:r['suite']=='90')]:
            if any(check(r) for r in groups['fixed6'].values()):
                out[key+'_'+label]=summarize_arms(subset(groups,check),'fixed6')
    return out


def main(h,out):
    ot=h/'overnight_physics';base=ot/'clock'
    group=load_groups(base/'rollout',('fixed6','full10','prefix_direct','prefix_turn','geo_flow'))
    second=load_groups(base/'replication',('fixed6','full10','prefix_direct','prefix_turn','fixed_early'))
    assert len(group['fixed6'])==48 and len(second['fixed6'])==50
    original=read(ot/'native_scores.json')
    for suffix,gs in [('clock',group),('replication',second)]:
        for m,vs in gs.items():assert original[suffix]['methods'][m]['solves']==sum(r['goal'] for r in vs.values())
    merged={**group['full10'],**second['full10']};cross=cross_actors(ot,merged)
    c=continuity(h)
    study=dict(overnight48=summarize_arms(group,'fixed6'),overnight50=summarize_arms(second,'fixed6'),overlap36=cross,prior=c,
        support='Across foundation clocks the same released π0.5, instruction, exterior+wrist images, measured state and initial motor plan are supplied. Later plans may change with calls and state. Across strong ACT vs released π0.5 the initialization sensors are matched, but the motor, training, cameras, available plans and budgets differ. The old 90 recovery branches use a stored source tape and annotated source reference. No foundation percentage is a direct comparison to a recovery percentage.',
        sources={str(p.relative_to(h)):digest(p) for p in (ot/'clock/protocol.json',ot/'clock/replication_protocol.json',ot/'native_scores.json',h/'continuity_medium/protocol.json')})
    save(out/'analysis/foundation.json',study)
    for key,data in [('48',study['overnight48']),('50',study['overnight50'])]+list(c.items()):
        print(key,[(k,v['a'],v['n'],v['matched_reset'],v['first_plan_equal']) for k,v in data.items()])
    print('36',[(k,v['a'],v['b']) for k,v in cross.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('h',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.h,a.out)
