"""Distinguish clock constraints from data-dependent decisions on recorded rollouts."""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path

import numpy as np

from clock import Clock


def read_rollouts(root, arm):
    rows = {}
    for trace in sorted((root / 'native').glob(f'wave*/{arm}/*.npz')):
        row = json.loads(trace.with_suffix('.json').read_text())
        key = row['suite'], row['task'], row['init']
        with np.load(trace) as data:
            rows[key] = (data['score'].copy(), data['action'].copy(), set(row['cut_steps']))
    if len(rows) != 32:
        raise ValueError(f'Expected 32 native traces for {arm}, got {len(rows)}')
    return rows


def schedule(arm, threshold, trace, med, donor):
    scores, actions, registered = trace
    replay, flat, donated = [Clock(arm, threshold) for _ in range(3)]
    counts = Counter()
    flat_cuts, donor_cuts = set(), set()
    previous = np.zeros(7, np.float32)
    donor_ticks = len(donor) // 32 * 32
    if donor_ticks == 0:
        raise ValueError('Missing complete donor-score block')
    for t, score in enumerate(scores):
        # Identical previous actions, quota occupancy and age; change only the current score.
        without_request = copy(replay).tick(t, previous, -np.inf)
        with_request = copy(replay).tick(t, previous, np.inf)
        neutral = copy(replay).tick(t, previous, med)
        fired = replay.tick(t, previous, float(score))
        if fired != (t in registered) or (without_request and not with_request):
            raise ValueError(f'Native gate disagrees with trace on tick {t}')
        if t % 32 == 0:
            kind = 'block_start'
        elif without_request:
            kind = 'forced'
        elif not with_request:
            kind = 'blocked'
        else:
            kind = 'optional'
        counts[f'{kind}_{"fire" if fired else "wait"}'] += 1
        if neutral != fired:
            counts['instant_changes_from_flat'] += 1
        if flat.tick(t, previous, med):
            flat_cuts.add(t)
        if donated.tick(t, previous, float(donor[t % donor_ticks])):
            donor_cuts.add(t)
        previous = actions[t]
    within_block = {t for t in registered if t % 32}
    for name, alternatives in [('constant', flat_cuts), ('other_start_score', donor_cuts)]:
        alternate = {t for t in alternatives if t % 32}
        counts[name + '_shared'] = len(within_block & alternate)
        counts[name + '_union'] = len(within_block | alternate)
        counts[name + '_native_only'] = len(within_block - alternate)
        counts[name + '_alternative_only'] = len(alternate - within_block)
    return dict(counts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    result = dict(
        endpoint='Retrospective timing diagnostic on saved target camera, robot and action histories.',
        flat_score='Median recorded score of the same head on all other instructions. Constant for this held instruction.',
        donor_score='Score at the same control index from the other initial state of the same instruction, cycling complete 32-step intervals.',
        test='At each actual gate state, evaluate both infinite score extremes and the native score. Alternative clock schedules are open-loop replays on saved histories; changing the schedule does not resimulate the actions or imply a goal outcome.',
        arms={})
    for arm in ['geometry', 'free']:
        threshold = json.loads((args.root / 'clock_models' / f'{arm}_s11.json').read_text())['threshold']
        rollouts = read_rollouts(args.root, arm)
        total, cases = Counter(), []
        for key, trace in rollouts.items():
            median = float(np.median(np.concatenate([v[0] for k, v in rollouts.items() if k[:2] != key[:2]])))
            other, = [v for k, v in rollouts.items() if k[:2] == key[:2] and k != key]
            counts = schedule(arm, threshold, trace, median, other[0])
            total.update(counts)
            cases.append(dict(spec=key, constant=median, counts=counts))
        result['arms'][arm] = dict(totals=dict(total), threshold=threshold, cases=cases)
    dest = args.root / 'analysis' / 'clock_evidence.json'
    temp = dest.with_suffix('.part')
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(dest)
    print(json.dumps({k: v['totals'] for k, v in result['arms'].items()}, indent=2))


if __name__ == '__main__':
    main()
