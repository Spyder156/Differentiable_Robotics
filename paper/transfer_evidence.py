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


def common_prefix(left,right):
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        n=min(int(a['steps']),int(b['steps']))
        different=set(a['cuts'].tolist()).symmetric_difference(b['cuts'].tolist())
        first=min((t for t in different if t<n),default=n)
        x,y=a['action'][:first],b['action'][:first]
        changes=np.flatnonzero(np.any(x!=y,axis=1))
        return dict(first_different_schedule=first if first<n else None,common_controls=first,
                    exact_actions=not len(changes),first_action_difference=int(changes[0]) if len(changes) else None,
                    max_action_difference=float(np.abs(x-y).max()) if first else 0.,
                    exact_measured_state=bool(np.array_equal(a['q'][:first],b['q'][:first])))


def export(study, out):
    score = study/'full_transfer/combined.json'
    if not score.is_file():
        return 0
    data = json.loads(score.read_text())
    dest = out/'transfer-traces.jsonl'
    auditfile = out/'transfer-control-audit.json'
    if not dest.exists() or not auditfile.exists() or dest.stat().st_mtime < score.stat().st_mtime:
        rows = []
        prefix_rows=[]
        durations={m:[0]*5 for m in ('geometry','free','fixed8')}
        for r in data['rows']:
            paths={}
            for mode in ('geometry','free','fixed8'):
                filename = f't{r["task"]:02d}_i{r["init"]:02d}_{mode}.npz'
                path = study/r['worker']/'native'/filename
                paths[mode]=path
                rec = trace(path, mode)
                cuts=rec['cuts']
                for block in range(rec['steps']//16):
                    durations[mode][cuts[2*block+1]-16*block-6]+=1
                expected = r[mode]
                if (rec['task'],rec['init'],rec['success'],rec['steps'],len(rec['cuts'])) != (
                        r['task'],r['init'],expected['success'],expected['steps'],expected['calls']):
                    raise ValueError(f'Result disagreement at {path}')
                rows.append(dict(worker=r['worker'],instruction=r['instruction'],scene=r['scene'],**rec))
            for control in ('free','fixed8'):
                prefix_rows.append(dict(task=r['task'],init=r['init'],worker=r['worker'],control=control,success_delta=r['geometry']['success']-r[control]['success'],
                                        **common_prefix(paths['geometry'],paths[control])))
        summaries={}
        for m in ('free','fixed8'):
            cases=[r for r in prefix_rows if r['control']==m]
            exact=[r for r in cases if r['exact_actions']]
            uncertain=len(cases)-len(exact);known=sum(r['success_delta'] for r in exact)
            summaries[m]=dict(n=len(cases),exact_before_schedule=len(exact),ever_different_schedule=sum(r['first_different_schedule'] is not None for r in cases),
                observed_delta=sum(r['success_delta'] for r in cases)/len(cases),
                bounded_if_flagged_unknown=[(known-uncertain)/len(cases),(known+uncertain)/len(cases)])
        audit=dict(durations=durations,first_durations=[6,7,8,9,10],pairs=prefix_rows,comparisons=summaries)
        tmp=auditfile.with_suffix('.part')
        tmp.write_text(json.dumps(audit,indent=2));tmp.replace(auditfile)
        tmp = dest.with_suffix('.part')
        tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
        tmp.replace(dest)
    template = Path(__file__).with_name('transfer_evidence.html').read_text()
    (out/'transfer.html').write_text(template.replace('{{DATA}}', json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')))
    return data['paired_starts']
