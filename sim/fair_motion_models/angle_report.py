"""Grade source-frozen literal-curvature clocks against independently verified native branches."""
import json
import time
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from angle_dispatch import CREDIT, ROOT, seal, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fair_motion_credit'))
from grade import interval, score


def conditioned_expectation(cases, picks):
    cells = defaultdict(list)
    for row in cases:
        if row['exact'] and row['eligible']:
            cells[(row['suite'], row['task'], row['stratum'])].append(row)
    measured = []
    expected = []
    labels = []
    for (suite, task, _), rows in cells.items():
        first = np.array([picks[r['id']] for r in rows], bool)
        now, later = np.array([r['goals'] for r in rows], float).T
        measured.extend(np.where(first, now, later))
        expected.extend(later + first.mean() * (now - later))
        labels.extend([f'{suite}/{task}'] * len(rows))
    delta = np.array(measured) - expected
    return dict(rows=len(measured), cells=len(cells), actual=int(sum(measured)),
                expected_random=float(sum(expected)), difference_pp=100*float(delta.mean()),
                interval_pp=interval(delta, labels))


def main():
    test = CREDIT / 'heldout/release'
    while not (test / 'verified.json').is_file() or not (ROOT / 'heldout/decision_lock.json').is_file():
        time.sleep(15)
    rows = json.loads((test / 'cases.json').read_text())
    lock = json.loads((ROOT / 'heldout/decision_lock.json').read_text())
    assert lock['decisions_sha256'] == sha(ROOT / 'heldout/decisions.json')
    decisions = json.loads((ROOT / 'heldout/decisions.json').read_text())['rows']
    assert set(lock['ids']) == {r['id'] for r in rows if r['eligible']}
    assert [r['id'] for r in decisions] == lock['ids'] and len(rows) == 240
    metadata = json.loads((ROOT / 'model_lock.json').read_text())
    fits = {tag: json.loads((ROOT / 'models' / (tag + '.json')).read_text()) for tag in metadata['fit']}
    for tag in fits:
        assert metadata['fit'][tag] == sha(ROOT / 'models' / (tag + '.json'))
    results = {}
    for tag in lock['methods']:
        results[tag] = {}
        for mode in ('zero','rate'):
            picked = {r['id']: r['choices'][tag][mode] for r in decisions}
            results[tag][mode] = dict(native=score(rows, picked), same_rate_within_task_stratum=conditioned_expectation(rows, picked))
    seal(ROOT/'report.json', dict(registered=len(rows), eligible=len(decisions), exact=sum(r['exact'] for r in rows),
        independent_native_release=sha(test/'verified.json'), predictions=sha(ROOT/'heldout/decision_lock.json'),
        distinct_selected_weights=len(set(metadata['weights'].values())), selected_steps={k:v.get('selected',0) for k,v in fits.items()},
        source_rate={k:[v['rate']['calls'],v['rate']['fixed10']] for k,v in fits.items()},
        threshold_rules='zero and source-calibrated camera-clock rate',
        controls={'always_defer':score(rows,{}),'always_earlier':score(rows,dict.fromkeys(lock['ids'],True))},
        results=results))


if __name__=='__main__':
    main()
