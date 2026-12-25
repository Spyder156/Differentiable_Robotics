"""Export task-level evidence and verify motor commands on the full novel-instruction panel."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def trace(path, mode):
    with np.load(path, allow_pickle=False) as z:
        cuts = z['cuts']
        actions, plans = z['action'], z['plans']
        steps = int(z['steps'])
        if str(z['mode']) != mode or len(actions) != steps or plans.shape != (len(cuts),10,7):
            raise ValueError(f'Invalid trace shape in {path}')
        if cuts[0] != 0 or np.any(np.diff(cuts) <= 0) or cuts[-1] >= steps:
            raise ValueError(f'Invalid query order in {path}')
        control = np.arange(steps)
        call = np.searchsorted(cuts, control, side='right')-1
        age = control-cuts[call]
        if any(age >= 10) or not np.array_equal(actions, plans[call,age]):
            raise ValueError(f'Applied actions differ from the recorded motor plans in {path}')
        return dict(mode=mode, task=int(z['task']), init=int(z['init']), success=int(z['success']),
                    steps=steps, cuts=cuts.tolist(), reset=str(z['sim_digest']), observation=str(z['camera_digest']),
                    first_plan=digest(plans[0]), applied_sha256=digest(actions),
                    trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def export(study, out):
    score = study/'full_transfer/combined.json'
    if not score.is_file():
        return 0
    data = json.loads(score.read_text())
    dest = out/'transfer-traces.jsonl'
    if not dest.exists() or dest.stat().st_mtime < score.stat().st_mtime:
        rows = []
        for r in data['rows']:
            for mode in ('geometry','free','fixed8'):
                filename = f't{r["task"]:02d}_i{r["init"]:02d}_{mode}.npz'
                path = study/r['worker']/'native'/filename
                rec = trace(path, mode)
                expected = r[mode]
                if (rec['task'],rec['init'],rec['success'],rec['steps'],len(rec['cuts'])) != (
                        r['task'],r['init'],expected['success'],expected['steps'],expected['calls']):
                    raise ValueError(f'Result disagreement at {path}')
                rows.append(dict(worker=r['worker'],instruction=r['instruction'],scene=r['scene'],**rec))
        tmp = dest.with_suffix('.part')
        tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
        tmp.replace(dest)
    template = Path(__file__).with_name('transfer_evidence.html').read_text()
    (out/'transfer.html').write_text(template.replace('{{DATA}}', json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')))
    return data['paired_starts']
