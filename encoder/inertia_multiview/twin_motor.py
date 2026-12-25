"""Convert held-object features into opposite-goal decisions and replay native motor outcomes."""
import json
import numpy as np
import torch
from camera import DATA,ROOT,digest
from encode_views import FrozenCameras
from train_views import now,save_json

TWIN=DATA/'grasp_branch/identity'
COLORS=('white','red')


def seal():
    out=ROOT/'motor';out.mkdir(exist_ok=True)
    readouts=json.loads((ROOT/'probe_freeze.json').read_text());cams=FrozenCameras()
    names=list(cams.models);heads=[]
    for name in names:
        path=ROOT/'probes'/f'{name}.pt'
        if digest(path)!=readouts['probes'][name]:raise RuntimeError(name)
        heads.append(torch.load(path,map_location='cpu',weights_only=True)['identity'])
    records=[]
    for cohort,base in [('original',TWIN),('fresh_replication',TWIN/'motor/fresh')]:
        manifest=[json.loads(line) for line in (base/'test.jsonl').read_text().splitlines()]
        grouped={}
        for r in manifest:grouped.setdefault(r['path'],[]).append(r)
        for j,(path,goals) in enumerate(sorted(grouped.items())):
            if sorted(r['instruction'] for r in goals)!=sorted(f'put the {k} mug on the plate' for k in COLORS):raise ValueError(path)
            uid=path.split('/')[-1].split('.')[0]
            if cohort=='original':
                with np.load(ROOT/'twin/test'/f'{uid}.npz') as f:z=f['z'].astype('float32')
            else:
                with np.load(base/path) as f:z=cams(f['rgb']).astype('float32')
            last=z[:,-4:].mean(1);x=np.concatenate((last,last-z[:,:4].mean(1)),axis=1)
            scores={name:float((x[k]-h['mean'].numpy())@h['readouts']['full']['weight'].numpy()+h['bias']) for k,(name,h) in enumerate(zip(names,heads))}
            for mode in ('single','synchronized','shuffled'):
                scores[mode]=float(np.mean([scores[f'{mode}_s{s}'] for s in (11,22,33)]))
            # A paired goal suite makes one refresh per physical trial a causal fixed budget.
            scores['alternating_color']=1 if j%2==0 else -1
            for color_index,color in enumerate(COLORS):
                decisions={name:int((s>=0)!=(color=='white')) for name,s in scores.items()}
                records.append(dict(cohort=cohort,uid=uid,goal=color,decision=decisions,scores=scores))
    lock=out/'decisions.json';save_json(lock,records)
    save_json(out/'decision_lock.json',dict(utc=now(),rows=len(records),decisions=digest(lock),readouts=digest(ROOT/'probe_freeze.json'),motor='pre-existing frozen affine BC controller; both cohorts use same visual retry target and 117/230 applied commands',
              information='One existing goal-free trained color score per RGB history; refresh iff inferred held color differs from goal. Exactly 48 refreshes among 96 goal trials per cohort. Prior cohort outcomes previously inspected for other gates.'))


def score():
    out=ROOT/'motor';locked=json.loads((out/'decision_lock.json').read_text())
    if digest(out/'decisions.json')!=locked['decisions']:raise RuntimeError('Decisions changed')
    data=json.loads((out/'decisions.json').read_text());table={}
    for cohort in ('original','fresh_replication'):
        folder=TWIN/'motor'/('original' if cohort=='original' else 'fresh')/'learned'
        rows=[r for r in data if r['cohort']==cohort];values={};calls={};expected={}
        for row in rows:
            color=COLORS.index(row['goal']);outcomes=json.loads((folder/f"{row['uid']}.json").read_text())
            if outcomes['states_verified']!=3:raise ValueError(row['uid'])
            successes=outcomes['success']
            names=dict(**row['decision'],always_continue=0,always_refresh=1)
            for method,decision in names.items():
                actual=int(successes[1+color if decision else 0][color])
                values.setdefault(method,[]).append(actual);calls[method]=calls.get(method,0)+decision
            expected[row['uid']]=outcomes['verified_fork']
        if len(expected)!=48:raise ValueError(cohort)
        table[cohort]=dict(n=len(rows),prefixes=len(expected),success={k:sum(v) for k,v in values.items()},calls=calls,verified_forks=expected)
    save_json(out/'results.json',dict(decision_lock=digest(out/'decision_lock.json'),cohorts=table))


if __name__=='__main__':
    seal()
    score()

