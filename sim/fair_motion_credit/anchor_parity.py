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


def exposure_control(root):
    from grade import interval
    cases=json.loads((root.parent/'native/protocol.json').read_text())['final']['cases']
    models=root.parent/'models'
    metadata=[json.loads((models/f'fixed_11_{steps}.json').read_text()) for steps in (2400,9600)]
    assert metadata[0]['source']==metadata[1]['source']
    assert metadata[0]['initial_state_sha256']==metadata[1]['initial_state_sha256']
    receipts=[dict(updates=m['steps'],batch=m['batch'],sampled_windows=m['steps']*m['batch'],parent=m['sha256'],
                   parameters=m['parameters'],initial_state=m['initial_state_sha256']) for m in metadata]
    rows=[]
    for case in cases:
        name=case['id']+'.npz'
        first=root/'native/fixed10'/name
        mature=root.parent/'native/final/9600/trials/fixed_11_live'/name
        if not(first.exists() and mature.exists()):
            continue
        with np.load(first) as a,np.load(mature) as b:
            assert np.array_equal(a['launch'],np.arange(0,len(a['a']),10))
            assert np.array_equal(b['launch'],np.arange(0,len(b['a']),10))
            target=a['terminals'].astype(int);assert np.array_equal(target,b['terminals'])
            lift=[bool((t['grasp'][:,target] & (t['rise'][:,target]>.025)).any()) for t in (a,b)]
            rows.append(dict(id=case['id'],instruction=case['suite']+'/'+str(case['task']),start_exact=bool(np.array_equal(a['start'],b['start'])),
                             goal=[int(t['success']) for t in (a,b)],steps=[len(t['a']) for t in (a,b)],calls=[len(t['launch']) for t in (a,b)],
                             named_target=bool(len(target)),held_lift=lift,hashes=[digest(first),digest(mature)]))
    if len(rows)!=len(cases):
        return dict(receipts=receipts,completed=len(rows),required=len(cases))
    goals=np.asarray([r['goal'] for r in rows]);change=goals[:,1]-goals[:,0]
    return dict(receipts=receipts,completed=len(rows),required=len(cases),start_exact=sum(r['start_exact'] for r in rows),
                goals=goals.sum(0).tolist(),mature_gains=int((change>0).sum()),mature_losses=int((change<0).sum()),
                effect_pp=100*float(change.mean()),paired_interval_pp=interval(change,[r['instruction'] for r in rows]),
                calls=np.sum([r['calls'] for r in rows],0).tolist(),steps=np.sum([r['steps'] for r in rows],0).tolist(),
                named_target=sum(r['named_target'] for r in rows),held_lift=np.sum([r['held_lift'] for r in rows],0).tolist(),rows=rows)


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
              source=source,target=target,target_enrolled=80,strict_fork_age_support=by_age,training_exposure=exposure_control(ROOT))
    record(ROOT/'native/independent_anchor.json',data)
    print('Independent actor, recoverable common commands:',sum(v['prefix_commands'] for v in source.values()),
          'source exact',sum(v['exact'] for v in source.values()),'of',len(source),
          'target exact',sum(v['exact'] for v in target.values()),'of',len(target))


if __name__=='__main__':
    run()
