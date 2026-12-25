"""Audit every common-cadence prefix across the five originally registered motor arms."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from donor_prefix import inspect


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    root=p.parse_args().root
    protocol=json.loads((root/'protocol.json').read_text());pairs=[]
    for i,wave in enumerate(protocol['waves'],1):
        folder=root/'native'/f'wave{i}'
        for suite,task,start in wave:
            name=f'{suite}_t{task:02d}_i{start:02d}.npz'
            for a,b in combinations(protocol['conditions'],2):
                r=inspect(folder/a/name,folder/b/name,a);r['candidate']=b
                pairs.append(r)
    expected=32*10
    if len(pairs)!=expected:raise ValueError('The registered pairwise panel is incomplete')
    bad=[dict(spec=r['spec'],arms=[r['reference'],r['candidate']],
              fields=[k for k,v in r['checks'].items() if v['different']]) for r in pairs
         if not r['full_initial_sim_identical'] or not r['full_initial_camera_proprio_identical'] or
         any(v['different'] for v in r['checks'].values())]
    report=dict(pairs=len(pairs),raw_controls=sum(r['first_different_clock_or_end'] for r in pairs),
                measured_states=sum(r['observed_state_count'] for r in pairs),
                complete_plans=sum(len(r['shared_query_steps']) for r in pairs),
                sampled_camera_pairs=sum(len(r['camera_steps']) for r in pairs),
                failures=bad,details=pairs)
    path=root/'analysis/common_prefix_audit.json';tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(report,indent=2));tmp.replace(path)
    print(json.dumps({k:v for k,v in report.items() if k!='details'}))


if __name__=='__main__':main()
