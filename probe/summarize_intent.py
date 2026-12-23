"""Summarize matched starts and controlled object displacement tests."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def main(root):
    trial_pattern = re.compile(r'^\[(spatial|object|goal) task (\d+) init (\d+)\] (SUCCESS|fail) steps (\d+) chunks (\d+)')
    results = {}
    references = {}
    by_mode = {}
    for mode in ('normal','zero','previous','fresh','blend','new_normal','new_fresh','new_blend'):
        trials = {}
        for line in (root/f'{mode}.log').read_text().splitlines():
            match = trial_pattern.match(line)
            if match:
                suite,task,init,outcome,steps,chunks = match.groups()
                key = (suite,int(task),int(init))
                if key in trials:
                    raise ValueError(f'Duplicate {key}')
                trials[key] = (outcome=='SUCCESS',int(steps),int(chunks))
        assert len(trials)==30
        cohort = 'new' if mode.startswith('new_') else 'original'
        if mode in ('normal','new_normal'):
            references[cohort] = trials
        ref = references[cohort]
        by_mode[mode] = trials
        assert ref.keys()==trials.keys()
        results[mode] = dict(success=sum(r[0] for r in trials.values()),
                        per_suite={s:sum(r[0] for k,r in trials.items() if k[0]==s) for s in ('spatial','object','goal')},
                        wins_vs_reference=sum(trials[k][0] and not ref[k][0] for k in ref),
                        losses_vs_reference=sum(ref[k][0] and not trials[k][0] for k in ref),
                        planner_calls_per_100=100*sum(r[2] for r in trials.values())/sum(r[1] for r in trials.values()))
    combined = {}
    for mode in ('normal','fresh','blend'):
        group = {**by_mode[mode], **by_mode['new_'+mode]}
        assert len(group)==60
        combined[mode] = group
    forecast = {}
    for mode,group in combined.items():
        forecast[mode] = dict(success=sum(r[0] for r in group.values()),n=len(group))
    forecast['blend_vs_fresh'] = dict(
        wins=sum(combined['blend'][k][0] and not combined['fresh'][k][0] for k in combined['fresh']),
        losses=sum(combined['fresh'][k][0] and not combined['blend'][k][0] for k in combined['fresh']))
    result = json.loads((root/'grasp.json').read_text())
    vision = {}
    for model,group in result.items():
        rows = group['pairs']
        ratio = np.array([r['object_over_jitter'] for r in rows])
        fine = np.array([r['offset_over_jitter'] for r in rows if r['offset_over_jitter'] is not None])
        vision[model] = dict(n=len(rows),tasks=len({r['id'].rsplit('_',1)[0] for r in rows}),
                       fine_n=len(fine),object_over_shift_median=float(np.median(ratio)),
                       object_exceeds_shift=int((ratio>1).sum()), fine_over_shift_median=float(np.median(fine)),
                       fine_exceeds_shift=int((fine>1).sum()), max_observation_mae=max(r['observation_mae'] for r in rows),
                       probe=group['probe'])
    summary = dict(rollout=results,forecast=forecast,vision=vision)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
