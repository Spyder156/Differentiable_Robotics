"""Score complete, case-paired six-policy waves from the frozen native outcome routers."""
import argparse
import json
from pathlib import Path

import numpy as np


def run(root):
    spec = json.loads((root/'lock.json').read_text())
    modes = spec['methods']
    files = list((root/'results').glob('*.npz'))
    records = {}
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            key = str(z['suite']), int(z['task']), int(z['init'])
            mode = str(z['mode'])
            cuts, lengths, steps = z['cuts'], z['durations'], int(z['steps'])
            if len(z['q']) != steps or len(z['actions']) != steps or steps <= 0:
                raise ValueError('Invalid recorded steps in '+path.name)
            if not (cuts[0] == 0 and lengths[0] == 10 and np.array_equal(np.diff(cuts), lengths[:-1])):
                raise ValueError('Issued plans do not reconstruct the schedule')
            for block in range(steps//20):
                idx = (cuts >= 20*block) & (cuts < 20*(block+1))
                if sum(idx) != 2 or sum(lengths[idx]) != 20:
                    raise ValueError('Unequal planning budget in '+path.name)
            records.setdefault(key, {})[mode] = dict(success=int(z['success']),steps=steps,
                    calls=len(cuts), blocks=int(((cuts>0)&(cuts%20==0)).sum()),
                    early=int(((cuts>0)&(cuts%20==0)&(lengths==5)).sum()), start=(str(z['start_digest']),str(z['sim_digest'])))
    completed = []
    for start in sorted({row[2] for row in spec['cases']}):
        cases = [tuple(row) for row in spec['cases'] if row[2] == start]
        if any(set(records.get(case[:3],{}))!=set(modes) for case in cases):
            continue
        for case in cases:
            if len({r['start'] for r in records[case[:3]].values()}) != 1:
                raise ValueError('Physical observations differ at reset')
        completed.append(start)
    groups = {}
    for group in sorted({row[3] for row in spec['cases']}):
        cases = [row for row in spec['cases'] if row[2] in completed and row[3]==group]
        if not cases:
            continue
        by_mode = {}
        for mode in modes:
            rows = [records[tuple(row[:3])][mode] for row in cases]
            by_mode[mode] = {field:sum(r[field] for r in rows) for field in ('success','steps','calls','early','blocks')}
        contrasts = {}
        for mode in modes[1:]:
            pairs = {}
            for suite,task,idx,_ in cases:
                r = records[(suite,task,idx)]
                pairs.setdefault((suite,task),[]).append(r['geometry']['success'] - r[mode]['success'])
            means = [np.mean(d) for d in pairs.values()]
            boot = np.random.default_rng(251225).choice(means, (10000,len(means))).mean(1)
            contrasts['geometry_minus_'+mode] = dict(task_macro=float(np.mean(means)),
                task_clustered_95=np.quantile(boot,[.025,.975]).tolist(),
                wins=sum(x==1 for vals in pairs.values() for x in vals),
                losses=sum(x==-1 for vals in pairs.values() for x in vals))
        groups[group] = dict(n=len(cases),tasks=len(pairs),arms=by_mode,contrasts=contrasts)
    result = dict(traces=len(files),complete_starts=completed,groups=groups)
    output = root/'summary.json'
    tmp = output.with_suffix('.part')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(output)
    print('Audited',len(files),'rollouts. Complete six-policy waves:',completed)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
