"""Check matched run outputs, aggregate frame-weighted errors, and estimate paired intervals."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(folder):
    config = json.loads((folder/'config.json').read_text())
    ids = {k: set(v) for k, v in config['ids'].items()}
    assert not (ids['train'] & ids['validation'] or ids['train'] & ids['unseen'] or ids['validation'] & ids['unseen'])
    results = {}
    differences = {}
    interventions = {}
    for split in ('validation', 'unseen'):
        values = {}
        interventions[split] = {}
        results[split] = {}
        for mode in config['modes']:
            seeds = []
            changes = []
            for seed in config['seeds']:
                data = json.loads((folder/f'{seed}_{mode}.json').read_text())
                rows = np.asarray(data[split])
                assert list(rows[:, 0]) == config['ids'][split]
                assert np.isfinite(rows).all() and np.all(rows[:, 6] >= rows[:, 7])
                seeds.append(rows)
                if split+'_forced_mid' in data:
                    mid = np.asarray(data[split+'_forced_mid'])
                    turn = np.asarray(data[split+'_forced_turn'])
                    assert np.array_equal(mid[:, :2], turn[:, :2]) and np.array_equal(mid[:, 6:], turn[:, 6:])
                    changes.append(float((turn[:,4] - mid[:,4]).sum()/mid[:,6].sum()))
            if changes:
                interventions[split][mode] = changes
            values[mode] = np.stack(seeds)
            totals = values[mode].sum(axis=1)
            stats = dict(true=totals[:,2]/totals[:,6], predicted=totals[:,4]/totals[:,6],
                         event_predicted=totals[:,5]/totals[:,7], segments_per_100=100*totals[:,8]/totals[:,6])
            results[split][mode] = {k: v.tolist() for k,v in stats.items()}
        differences[split] = {}
        for arm, reference in [('geometric','fixed'), ('geometric','shuffled'),
                               ('credit','detached'), ('credit','midpoint'),
                               ('causal_credit','causal_detached'), ('causal_credit','midpoint')]:
            if arm not in values or reference not in values:
                continue
            a, b = values[arm], values[reference]
            assert np.array_equal(a[:, :, 6:8], b[:, :, 6:8])
            # Paired bootstrap over tasks, conditional on these training seeds.
            tasks = a[0,:,1]
            task_totals = np.stack([a[:, tasks==task].sum(1).mean(0) for task in np.unique(tasks)])
            ref_totals = np.stack([b[:, tasks==task].sum(1).mean(0) for task in np.unique(tasks)])
            rng = np.random.default_rng(290)
            picks = rng.integers(len(task_totals), size=(5000,len(task_totals)))
            va, vb = task_totals[picks].sum(1), ref_totals[picks].sum(1)
            diff = (va[:,4]-vb[:,4])/va[:,6]
            differences[split][arm+' minus '+reference] = dict(
                mean=float((task_totals[:,4]-ref_totals[:,4]).sum()/task_totals[:,6].sum()),
                ci=np.quantile(diff,[0.025,0.975]).tolist())
    return dict(results=results, paired_differences=differences, turn_minus_midpoint_same_model=interventions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    summary = summarize(folder)
    (folder/'aggregate.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    for split, methods in summary['results'].items():
        for method, metrics in methods.items():
            print(split, method, {k:round(np.mean(v),5) for k,v in metrics.items()})
        print(summary['paired_differences'][split])
