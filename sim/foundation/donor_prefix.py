"""Compare every saved observation and motor proposal before the first different clock."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def difference(a, b):
    if a.shape != b.shape:
        raise ValueError(f'Different recorded array shapes {a.shape} and {b.shape}')
    diff = np.abs(a.astype('float64') - b.astype('float64'))
    return dict(n=int(diff.size), different=int(np.count_nonzero(diff)), maximum=float(diff.max(initial=0)))


def inspect(original, donated, name):
    ref = json.loads(original.with_suffix('.json').read_text())
    test = json.loads(donated.with_suffix('.json').read_text())
    end = min(ref['steps'], test['steps'])
    a_cuts, b_cuts = set(ref['cut_steps']), set(test['cut_steps'])
    fork = next((t for t in range(end) if (t in a_cuts) != (t in b_cuts)), end)
    checks = {}
    with np.load(original) as a, np.load(donated) as b:
        # The current observation at the decision itself precedes the first divergent action.
        obs_end = min(fork+1, len(a['state']), len(b['state']))
        checks['applied_controls'] = difference(a['action'][:fork], b['action'][:fork])
        checks['measured_state'] = difference(a['state'][:obs_end], b['state'][:obs_end])
        queries = sorted(t for t in a_cuts if t < fork)
        ordinal = len(queries)
        checks['full_motor_proposals'] = difference(a['plans'][:ordinal], b['plans'][:ordinal])
        checks['query_noise_seeds'] = dict(n=ordinal,
            different=int(np.count_nonzero(a['noise_seeds'][:ordinal] != b['noise_seeds'][:ordinal])))
        ta, tb = a['frame_steps'], b['frame_steps']
        camera_steps = sorted(set(ta[ta <= fork].tolist()) & set(tb[tb <= fork].tolist()))
        ai, bi = np.searchsorted(ta, camera_steps), np.searchsorted(tb, camera_steps)
        for cam in ['rgb', 'wrist']:
            checks[cam] = difference(a[cam][ai], b[cam][bi])
    return dict(reference=name, spec=[test['suite'],test['task'],test['init']], first_different_clock_or_end=fork,
                observed_state_count=obs_end, camera_steps=camera_steps, shared_query_steps=queries,
                full_initial_sim_identical=(ref['initial_sim_sha256'] == test['initial_sim_sha256']),
                full_initial_camera_proprio_identical=(ref['initial_camera_proprio_sha256'] == test['initial_camera_proprio_sha256']),
                checks=checks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    out = root / 'donor_clock'
    cases = []
    for d in sorted((out/'native').glob('wave*/donor_geometry/*.npz')):
        for arm in ['geometry', 'fixed8']:
            original = root/'native'/d.parent.parent.name/arm/d.name
            cases.append(inspect(original, d, arm))
    if len(cases) != 64:
        raise ValueError(f'Expected 32 × 2 common-prefix audits, got {len(cases)}')
    units = Counter()
    failed = []
    for case in cases:
        units['physical_starts_checked'] += 1
        units['observed_states_checked'] += case['observed_state_count']
        units['camera_pairs_checked'] += len(case['camera_steps'])
        units['complete_motor_plans_checked'] += len(case['shared_query_steps'])
        units['controls_checked'] += case['first_different_clock_or_end']
        if (not case['full_initial_sim_identical'] or not case['full_initial_camera_proprio_identical'] or
                any(x['different'] for x in case['checks'].values())):
            failed.append([case['spec'], case['reference']])
    record = dict(scope='Every available measured state, common raw action proposal and recorded paired camera before or at the first clock disagreement. Stored cameras are stride-eight spatially subsampled observations; full-resolution reset signatures are checked separately.',
                  units=dict(units), failures=failed, cases=cases)
    dest = out/'prefix_audit.json'
    tmp = dest.with_suffix('.part')
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(dest)
    print(json.dumps(dict(units=dict(units), failures=failed)))


if __name__ == '__main__':
    main()
