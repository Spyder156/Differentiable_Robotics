"""Quantify how predictable a live boundary is from its age alone on new instructions/layouts."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit import write
from statistics import arm


MIN_AGE,MAX_AGE=3,20


def sequence(path):
    with np.load(path) as t:
        n=int(t['steps']);ticks=t['launch'];age=np.arange(n)-ticks[np.maximum(0,np.searchsorted(ticks,np.arange(n),side='left')-1)]
        eligible=(age>=MIN_AGE)&(age<MAX_AGE);candidates=np.flatnonzero(eligible)
        if 'candidate_tick' in t:
            if not np.array_equal(t['candidate_tick'],candidates):return None
        elif len(candidates):return None
        election=np.isin(candidates,ticks);ids=t['terminals'].astype(int)
        # rows of native measurements index observations 0..n inclusive; an election at t sees those at t.
        contacts=t['grasp'][:n,ids].any(axis=1) if len(ids) else np.zeros(n,dtype=bool)
        closing=t['prev'][:,6]>0;grip_change=np.r_[False,closing[1:]!=closing[:-1]]
        contact_on=np.r_[False,contacts[1:]&~contacts[:-1]]
        def recent(flag):return np.convolve(flag.astype(int),np.ones(4,dtype=int),'full')[:n][candidates]>0
        return dict(age=age[candidates],y=election,score=t['scores'][candidates],threshold=t['candidate_threshold'] if len(candidates) else np.asarray([]),
            recently_gripper=recent(grip_change),recently_contact=recent(contact_on),physical_target=bool(len(ids)),
            forced=int(np.sum(age[ticks]==MAX_AGE)),paid=len(ticks),n=n,task=(str(t['suite']),int(t['task'])))


def learn(data):
    ages=np.concatenate([r['age']for r in data]);calls=np.concatenate([r['y']for r in data]);cnt=np.bincount(ages,minlength=MAX_AGE+1)
    yes=np.bincount(ages,weights=calls,minlength=MAX_AGE+1)
    return (yes+.5)/(cnt+1),float((calls.sum()+.5)/(len(calls)+1)),cnt.tolist()


def source_adjusted(data,h,p):
    a=np.concatenate([r['age']for r in data]);y=np.concatenate([r['y']for r in data]);pr=h[a];allr=[]
    for r in data:
        age=r['age'];elect=r['y'];baseline=h[age]
        item=dict(task=r['task'],eligible=len(age),actual=int(elect.sum()),expected_age=float(baseline.sum()),
                  forced=r['forced'],paid=r['paid'],native_ticks=r['n'])
        for key in ('recently_gripper','recently_contact'):
            mask=r[key];item[key]=dict(n=int(mask.sum()),actual=int(elect[mask].sum()),expected=float(baseline[mask].sum()))
        allr.append(item)
    def event(key):
        items=[r[key]for r in allr];n=sum(i['n']for i in items);actual=sum(i['actual']for i in items);expected=sum(i['expected']for i in items)
        return dict(eligible_ticks=n,elected=actual,expected_source_age_only=expected,excess_points=100*(actual-expected)/n if n else None)
    return dict(n_trials=len(data),unique_tasks=len({r['task']for r in data}),eligible_ticks=len(a),elections=int(y.sum()),
        brier_age=float(np.square(y-pr).mean()),brier_source_constant=float(np.square(y-p).mean()),
        log_loss_age=float(-np.where(y,np.log(pr),np.log1p(-pr)).mean()),log_loss_source_constant=float(-np.where(y,np.log(p),np.log1p(-p)).mean()),
        accuracy_age_threshold_half=float((y==(pr>.5)).mean()),always_wait_accuracy=float(1-y.mean()),
        forced_deadline_queries=sum(r['forced'] for r in data),paid_queries=sum(r['paid']for r in data),
        contact=event('recently_contact'),applied_gripper_change=event('recently_gripper'),per_trial=allr)


def run(root):
    output={}
    for folder in sorted(root.rglob('trials')):
        group=folder.parent;stages=group.relative_to(root).parts
        if 'final' not in stages and 'stress' not in stages:continue
        qual=group.parent.parent/'qualification'/group.name/'trials'
        if stages[0]in('native_rate','rate_replication'):qual=root/'native_rate/source_check/9600/trials'
        if stages[0]=='reserve':qual=root/'intact/qualification/2400/trials'
        for sub in sorted(folder.iterdir()):
            mode,seed,clock=arm(sub.name)
            if clock!='live' or mode not in ('direct','turn','magnitude','magnitude_stop'):continue
            cases=sorted(sub.glob('*.npz'));refs=sorted((qual/sub.name).glob('*.npz'))
            if not cases or len(refs)!=6:continue
            source=[sequence(p)for p in refs];assert all(r is not None for r in source)
            h,p,cnt=learn(source);observed=[sequence(c)for c in cases];assert all(r is not None for r in observed)
            result=source_adjusted(observed,h,p)
            result.update(source_cases=[c.stem for c in refs],source_hazard_by_age=h.tolist(),source_at_risk=cnt,
                cases=[c.stem for c in cases],source_constant=p,
                physical_event_definition='Contact field indicates onset of recorded bilateral grasp on a named target. Gripper field uses a sign change in the previously applied actual motor command. Both windows are causal, at or in 3 ticks preceding a candidate.',
                interpretation='A source-only renewal-age hazard forecasts observed requested boundaries. Associations can reflect task composition or phase.')
            output['/'.join((*stages,sub.name))]=result
    write(root/'clock_evidence.json',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);run(parser.parse_args().root)
