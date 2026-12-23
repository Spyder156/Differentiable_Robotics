"""Aggregate rollout successes, realized budgets and paired wins on identical starts."""
import argparse
import json
from pathlib import Path


def analyze(folder):
    rows = json.loads((folder/'rollouts.json').read_text()) + json.loads((folder/'forced_midpoint.json').read_text())
    modes = {}
    for row in rows:
        key = row['suite'], row['task'], row['init']
        results = modes.setdefault(row['mode'], {})
        if key in results:
            raise ValueError(f'Duplicate rollout {key}')
        results[key] = row
    base = modes['midpoint']
    stats = {}
    for mode, results in modes.items():
        if results.keys() != base.keys():
            raise ValueError(f'Unpaired starts in {mode}')
        steps = sum(row['steps'] for row in results.values())
        moves = sum(row['moves'] for row in results.values())
        stats[mode] = dict(success=sum(row['success'] for row in results.values()), n=len(results),
                           decisions_per_100=100*moves/steps,
                           suite_success={suite:sum(r['success'] for r in results.values() if r['suite']==suite)
                                          for suite in ('spatial','object','goal')})
    pairs = {}
    for reference in ('midpoint','causal_detached','credit_at_midpoint'):
        credit, other = modes['causal_credit'], modes[reference]
        pairs[reference] = dict(credit_only=sum(credit[k]['success'] and not other[k]['success'] for k in base),
                                reference_only=sum(other[k]['success'] and not credit[k]['success'] for k in base))
    return dict(methods=stats, paired_with_causal_credit=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder = parser.parse_args().folder
    summary = json.dumps(analyze(folder), indent=2)
    (folder/'rollout_summary.json').write_text(summary)
    print(summary)
