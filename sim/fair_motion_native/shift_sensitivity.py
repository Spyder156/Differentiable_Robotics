"""Report what a real object displacement changed in the two cameras, motor and terminal goal."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from audit import first, write


def row_for(shifted, reference, tag, cached):
    with np.load(shifted) as a, np.load(reference) as b:
        n = min(int(a['steps']), int(b['steps']))
        prefix = min(n, 23)
        item = dict(tag=tag, id=shifted.stem, reference=reference.stem, n_common=n,
                    prefix=prefix, strictly_equal=cached['strict_pre_pulse'],
                    complete_goals=[bool(b['success']), bool(a['success'])])
        # Stored visual tokens and enriched state use FP16 for diagnostics; executed commands retain FP32.
        for key in ('img', 'wrist_img', 'q', 'a', 'prev', 'front_tokens', 'wrist_tokens', 'state'):
            if key not in a or key not in b:
                continue
            x, y = a[key][:prefix], b[key][:prefix]
            first_change = first(x, y)
            stats = dict(first=first_change, unequal_ticks=int(np.any((x != y).reshape(prefix, -1), axis=1).sum()))
            if first_change is not None and x.dtype.kind in 'fi':
                difference = x.astype(np.float32) - y.astype(np.float32)
                stats['max_abs'] = float(np.abs(difference).max())
            item[key] = stats
        item['first_post_eligible_changed_query'] = cached['first_changed_query']
        if item['first_post_eligible_changed_query'] is not None:
            item['changed_query_before_pulse'] = item['first_post_eligible_changed_query'] <= 22
        return item


def totals(rows):
    pairs = [row['complete_goals'] for row in rows]
    return dict(cases=len(rows), nominal_success=sum(a for a, b in pairs), displaced_success=sum(b for a, b in pairs),
                gains=sum((not a) and b for a, b in pairs), losses=sum(a and (not b) for a, b in pairs))


def evaluate(root):
    original = root / 'physical_shift_checks.json'
    if not original.exists():
        return
    checks = json.loads(original.read_text())
    output = {}
    for stage, comparison in checks.items():
        runs = root / stage
        clean = runs.parent.parent / 'final' / runs.name / 'trials'
        summaries = defaultdict(list)
        failures = []
        for case in comparison['cases']:
            name = case['tag']
            summaries[name].append(case)
            if case['strict_pre_pulse']:
                continue
            failures.append(row_for(runs / 'trials' / name / (case['id'] + '.npz'),
                                    clean / name / (case['nominal'] + '.npz'), name, case))
        per_policy = {}
        for name, cases in summaries.items():
            all_cases = [dict(complete_goals=r['success']) for r in cases]
            strict = [s for s, r in zip(all_cases, cases) if r['strict_pre_pulse']]
            used = [s for s, r in zip(all_cases, cases) if
                    all(r['prefix_first_differences'][k] is None for k in ('q','prev','a')) and r['strict_start']]
            # Each clean task/layout is intentionally compared to each perturbation direction.
            per_policy[name] = dict(all=totals(all_cases), strict_cameras_state_commands=totals(strict),
                                    exact_state_commands=totals(used))
        counts = Counter(key for r in failures for key in ('img','wrist_img','q','a','prev','front_tokens','wrist_tokens','state')
                         if key in r and r[key]['unequal_ticks'])
        output[stage] = dict(nominal_vs_displaced_pairs=comparison['matched'], pre_pulse_strict=comparison['strict'],
                             changed_by_channel=dict(counts),per_policy=per_policy,failures=failures)
    write(root / 'shift_sensitivity.json', dict(
        definition='After choosing action 22, the simulator moves the actual requested free object by +/-30 mm. The comparison includes observations and applied actions through tick22. Each nominal task/layout appears once per direction. Camera hashes are full uint8. Stored regional tokens and enriched states use FP16. Applied commands and robot measurements use native precision.',
        cohorts=output))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    evaluate(parser.parse_args().root)
