"""Compare the same trained actor in independent native runners through the first scheduling difference."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from protocol import ROOT, digest, record


def first_change(a, b):
    assert len(a)==len(b)
    if not len(a):
        return None
    changed=np.flatnonzero(np.any((a!=b).reshape(len(a),-1),axis=1))
    return int(changed[0]) if len(changed) else None


def compare(reference, tested, stop=None):
    with np.load(reference) as x,np.load(tested) as y:
        n=min(len(x['a']),len(y['a']))
        if stop is not None:
            n=min(n,stop)
        schedules=set(x['launch'][x['launch']<n]) ^ set(y['launch'][y['launch']<n])
        prefix=int(min(schedules,default=n))
        fields={'exterior':('img','front_hash'),'wrist':('wrist_img','wrist_hash'),
                'measured_state':('q','q'),'previous_action':('prev','prev'),'commands':('a','a')}
        differences={k:first_change(x[a][:prefix],y[b][:prefix]) for k,(a,b) in fields.items()}
        original=x['proposal'][x['launch']<prefix]
        repeat=y['proposal'][y['launch']<prefix]
        differences['issued_plan']=first_change(original,repeat)
        if 'start' in y:
            initial_components=(x['start']==y['start']).tolist()
        else:
            initial_components=[str(x['start'][0])==str(y['physics'][0]),str(x['start'][1])==str(y['front_hash'][0]),
                                str(x['start'][2])==str(y['wrist_hash'][0]),bool(np.array_equal(x['q'][0],y['q'][0]))]
        row=dict(prefix_commands=prefix,first_differences=differences,reset_components=initial_components,
                 exact=all(initial_components) and all(v is None for v in differences.values()),
                 source_sha256=digest(reference),repeat_sha256=digest(tested))
        if stop is None:
            row.update(same_duration=len(x['a'])==len(y['a']),same_query_schedule=bool(np.array_equal(x['launch'],y['launch'])),
                       same_terminal=bool(np.array_equal(x['end'],y['end'])),goals=[int(x['success']),int(y['success'])],
                       applied=[len(x['a']),len(y['a'])])
    return row


def run():
    native=ROOT.parent/'native'
    train_cases=json.loads((ROOT/'source/release/cases.json').read_text())
    source={}
    for c in train_cases:
        if c['stratum']!='uniform':
            continue
        src=native/'qualification/2400/trials/fixed_11_live'/(c['scene']+'_nominal.npz')
        if src.exists():
            archive=ROOT/'source/branches'/(c['id']+'_now.npz')
            stop=c['fork'] if c['fork']>=0 else c['steps'][0]
            source[c['id']]=compare(src,archive,stop)
    assert len(source)==6
    by_age={}
    for cohort in ('source','heldout'):
        bins={}
        for c in json.loads((ROOT/cohort/'release/cases.json').read_text()):
            if not c['eligible']:
                continue
            age=c['fork']-c['origin']
            group='before_ten' if age<10 else 'at_ten' if age==10 else 'after_ten'
            early,late=c['goals']
            bins.setdefault(group,Counter()).update(n=1,earlier_only=int(early>late),defer_only=int(early<late))
        by_age[cohort]=bins
    target={}
    for own in sorted((ROOT/'native/fixed10').glob('*.npz')):
        independent=native/'final/2400/trials/fixed_11_live'/own.name
        if independent.is_file():
            target[own.stem]=compare(independent,own)
    data=dict(parent=json.loads((ROOT/'source/source_lock.json').read_text())['actor'],
              instruction='The common fixed actor was independently executed on the same device. A source pair is compared only until either the independent regular schedule or the registered fork collector changes its next query. Intervened held-plan ages can exceed the original ten controls. Final tests compare entire trajectories, irrespective of parity.',
              source=source,target=target,target_enrolled=80,strict_fork_age_support=by_age)
    record(ROOT/'native/independent_anchor.json',data)
    print('Independent actor, recoverable common commands:',sum(v['prefix_commands'] for v in source.values()),
          'source exact',sum(v['exact'] for v in source.values()),'of',len(source),
          'target exact',sum(v['exact'] for v in target.values()),'of',len(target))


if __name__=='__main__':
    run()
