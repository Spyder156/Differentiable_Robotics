"""Verify the independent five-opportunity live study and its matched branch-table predictions."""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
from common import read,digest,save,paired


def verify(root):
    src=root/'phase_grid';protocol=read(src/'protocol.json');score=read(src/'fit/scores.json');live=read(src/'live_summary.json')
    src_n=sum(r['split']=='source' for r in protocol['rows'])
    roster={r['id']:r for r in protocol['rows'] if r['split']=='test'}
    assert src_n==12 and len(roster)==18 and len(live['rows'])==36
    physical=defaultdict(dict)
    for row in live['rows']:
        assert row['initial_equal'] and row['decision_equal'] and row['goal']==row['estimated'] and row['predecision_action_max']==0 and row['chosen_tick']==row['actual_tick']
        physical[row['method']][row['id']]=row
    assert set(physical)=={'signed','direct'} and all(set(x)==set(roster)for x in physical.values())
    ids=sorted(roster);groups=[roster[i]['task_name'] for i in ids]
    match=paired([physical['signed'][i]['goal'] for i in ids],[physical['direct'][i]['goal'] for i in ids],groups)
    same={}
    for k in physical:
        seen=defaultdict(set)
        for i,v in physical[k].items():seen[roster[i]['task_name']].add(v['actual_tick'])
        same[k]=sum(len(v)==1 for v in seen.values())
    states=score['statistics']['all']
    for arm in physical:assert sum(v['goal'] for v in physical[arm].values())==states[arm]['completed']
    save(root/'analysis/phase_grid.json',dict(protocol=digest(src/'protocol.json'),native=digest(src/'live_summary.json'),source_starts=src_n,
         fresh_starts=len(ids),true_live_trials=36,grid=protocol['grid'],same_timing_across_physical_conditions=same,
         return_counts={k:states[k]['completed'] for k in ('signed','direct','carry','source_constant','hindsight')},paired=match))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
