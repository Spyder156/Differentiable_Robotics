"""Score frozen cross-task choices on independent genuine action samples."""
import argparse
import json
from pathlib import Path
import numpy as np
from fit import costs
from donor_collect import digest


def score(root):
    spec=json.loads((root/'registration.json').read_text());lock=json.loads((root/'heads/lock.json').read_text())
    assert lock['protocol']==digest(root/'registration.json') and digest(root/'code/score.py')==spec['source_hash']['score.py']
    rows=spec['test'];names=[w['name'] for w in rows];assert names==lock['test_names']
    table=costs(root,rows,np.maximum(spec['source_action_std'],.001),'test');assert table.shape==(80,2,5)
    idx=np.arange(len(rows));tasks=np.array([w['task'] for w in rows]);groups=np.unique(tasks);rng=np.random.default_rng(906071)
    draw=rng.integers(0,len(groups),(10000,len(groups)))
    def summ(diff):
        means=np.stack([diff[tasks==t].mean(0) for t in groups]);macro=means.mean(1)
        return dict(mean=float(macro.mean()),task95=np.percentile(macro[draw].mean(1),[2.5,97.5]).tolist(),draws=means.mean(0).tolist(),per_task=macro.tolist())
    decisions=dict(lock['choices'],fixed8=[2]*len(rows))
    saved={k:table[idx,:,np.asarray(p)] for k,p in decisions.items()}
    metrics={}
    for mode in ('geometry','free'):
        for other in ('single','breadth','fixed8'):
            ref='fixed8' if other=='fixed8' else other+'_'+mode
            metrics[mode+'_expected_vs_'+other]=summ(saved[ref]-saved['expected_'+mode])
    out=dict(protocol=digest(root/'registration.json'),heads=digest(root/'heads/lock.json'),windows=len(rows),episodes=len({w['episode'] for w in rows}),
             costs={k:summ(v) for k,v in saved.items()},contrasts=metrics,win_ticks={k:np.bincount(p,minlength=5).tolist() for k,p in decisions.items()},
             oracle=summ(table.min(2)),positive_sign='Reduction in normalized seven-command error on both independent held-out diffusion draws.')
    (root/'results.json').write_text(json.dumps(out,indent=2));print({k:(round(v['mean'],6),v['task95']) for k,v in metrics.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();score(args.root)

