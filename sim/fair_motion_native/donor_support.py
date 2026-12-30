"""Measure where donated times are truly recorded, including the donor's terminal partial chunk."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit import write


def covered_estimates(group, path, recipient, donor, transfer):
    if str(recipient['study'])=='pilot':
        return {}
    donor_steps=int(donor['steps'])
    replay=[0]
    durations=transfer['durations']
    while replay[-1]<donor_steps:
        replay.append(replay[-1]+durations[(len(replay)-1)%len(durations)])
    times=np.arange(donor_steps)
    first_conflict=np.flatnonzero(np.isin(times,replay)!=np.isin(times,donor['launch']))
    horizon=int(first_conflict[0]) if len(first_conflict) else donor_steps
    live_path=group/'trials'/(path.parent.name.rsplit('_',1)[0]+'_live')/(path.stem+'.npz')
    assert live_path.exists() and horizon>0
    def at_cap(tape):
        steps=min(horizon,int(tape['steps']))
        success=bool(np.all(tape['clauses'][steps]))
        assert success==(bool(tape['success']) and int(tape['steps'])<=horizon)
        return dict(success=success,ticks=steps,queries=int(np.sum(tape['launch']<steps)))
    with np.load(live_path) as live:
        assert np.array_equal(live['start'],recipient['start'])
        return dict(horizon=horizon,source_steps=donor_steps,future_live=at_cap(live),future_donor=at_cap(recipient),
                    suite=str(live['suite']),task=int(live['task']))


def capped_summary(cases):
    rows=[r['supported'] for r in cases if r.get('supported')]
    if not rows:
        return {}
    tasks=sorted({(r['suite'],r['task']) for r in rows})
    rng=np.random.default_rng(24681)
    sizes=np.asarray([sum((r['suite'],r['task'])==task for r in rows) for task in tasks])
    changes=np.asarray([sum(int(r['future_live']['success'])-int(r['future_donor']['success'])
                            for r in rows if (r['suite'],r['task'])==task) for task in tasks])
    draws=rng.multinomial(len(tasks),np.ones(len(tasks))/len(tasks),size=5000)
    interval=np.quantile(100*(draws@changes)/(draws@sizes),[.025,.975])
    summary=dict(horizons=[r['horizon'] for r in rows], n=len(rows),tasks=len(tasks),
                 gains=sum(r['future_live']['success'] and not r['future_donor']['success'] for r in rows),
                 losses=sum(r['future_donor']['success'] and not r['future_live']['success'] for r in rows),
                 task_cluster_95_pp=interval.tolist())
    for name in ('future_live','future_donor'):
        summary[name]={k:sum(r[name][k] for r in rows) for k in ('success','queries','ticks')}
    return summary


def inspect(group, path):
    with np.load(path) as recipient:
        transfer = json.loads(str(recipient['donor_link']))
        donor_path = group / transfer['source']
        with np.load(donor_path) as donor:
            steps = int(recipient['steps'])
            donor_steps = int(donor['steps'])
            queries = recipient['launch']
            donor_queries = donor['launch']
            overlap = min(steps, donor_steps)
            times = np.arange(overlap)
            difference = np.flatnonzero(np.isin(times, queries) != np.isin(times, donor_queries))
            last = int(donor_queries[-1])
            # Counting by launches distinguishes consulting a cycled tape from a changed decision.
            return dict(id=str(recipient['id']), source=str(donor['id']), steps=steps, donor_steps=donor_steps,
                        supported=covered_estimates(group,path,recipient,donor,transfer),
                        max_shared_ticks=overlap, actual_queries=len(queries),
                        first_different_clock_before_donor_end=int(difference[0]) if len(difference) else None,
                        differing_clock_ticks_before_donor_end=len(difference),
                        donor_last_observed_query=last, donor_terminal_observations_after_last_query=donor_steps-last,
                        recipient_ticks_after_donor_ended=max(0,steps-donor_steps),
                        recipient_queries_at_or_after_donor_end=int(np.sum(queries>=donor_steps)),
                        success=bool(recipient['success']))


def report(root):
    records = {}
    pooled = {}
    for folder in sorted(root.rglob('trials')):
        rows = defaultdict(list)
        group = folder.parent
        for condition in sorted(folder.iterdir()):
            if not condition.name.endswith(('_donor','_opposite')):
                continue
            for path in sorted(condition.glob('*.npz')):
                cache = group / 'donor_support' / condition.name / (path.stem+'.json')
                row=json.loads(cache.read_text()) if cache.exists() else {}
                if 'supported' not in row:
                    row = inspect(group,path)
                    write(cache,row)
                rows[condition.name].append(row)
        for name, cases in rows.items():
            covered = [r for r in cases if r['recipient_ticks_after_donor_ended']==0 and
                       r['first_different_clock_before_donor_end'] is None]
            records[str((group/name).relative_to(root))] = dict(cases=len(cases),
                exact_before_either_episode_ends=sum(r['first_different_clock_before_donor_end'] is None for r in cases),
                cases_with_extra_queries=sum(bool(r['recipient_queries_at_or_after_donor_end']) for r in cases),
                extra_queries=sum(r['recipient_queries_at_or_after_donor_end'] for r in cases),
                all_queries=sum(r['actual_queries'] for r in cases),
                supported_native_horizon=capped_summary(cases),cases_entirely_covered=len(covered), covered_goal_count=sum(r['success'] for r in covered),
                recipient_ticks_after_donor_ended=sum(r['recipient_ticks_after_donor_ended'] for r in cases), per_case=cases)
        by_actor=defaultdict(list)
        for name,cases in rows.items():
            model,seed,schedule=name.rsplit('_',2)
            by_actor[(model,schedule)].extend(cases)
        for (model,schedule),cases in by_actor.items():
            pooled[str(group.relative_to(root))+'/'+model+'_'+schedule]=capped_summary(cases)
    write(root/'donor_coverage.json',dict(
        interpretation='The donor supplies recorded complete durations and the recipient cycles them if necessary. The final partially observed duration can produce a time difference even before the donor episode ends. The overlap metric uses all actual recorded donor launches until either episode terminates. The supported native horizon uses only the opposite-layout donor: stop both recipient policies before the first clock disagreement with a real donor observation or at donor termination. The official target clauses, paid queries and controls are scored at that identical exogenous cutoff. Other coverage groups condition on recipient termination and are descriptive.',
        cohorts=records,all_fits=pooled))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
