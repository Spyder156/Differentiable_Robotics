"""Register two simple cadences against the same 72 task instructions."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(study):
    root=study/'static_cadence'
    root.mkdir(exist_ok=True)
    code=Path(__file__).parent
    rows=[]
    for group in ('unseen_instructions','full_transfer'):
        data=json.loads((study/group/'protocol.json').read_text())
        for x in data['instructions']:
            rows.append(dict(**x,init=17,group=group))
    rows.sort(key=lambda x:hashlib.sha256(f'static-cadence/251225/{x["task"]}/{x["instruction"]}'.encode()).digest())
    if len(rows)!=72 or len({x['instruction'] for x in rows})!=72:raise ValueError('Novel instruction catalogue changed')
    for index,row in enumerate(rows):row['shard']=index%3
    spec=dict(cases=rows,modes=[9,10],initial_state=17,selection='All 72 normalized instruction names. Shards contain only prespecified named tasks.',
              files={n:sha(code/n) for n in ('README.md','register.py','run.py','score.py')})
    dest=root/'protocol.json'
    if dest.exists() and json.loads(dest.read_text())!=spec:raise ValueError('Cadence registration changed')
    dest.write_text(json.dumps(spec,indent=2))


def references(study):
    root=study/'static_cadence';spec=json.loads((root/'protocol.json').read_text())
    import numpy as np
    rows={}
    for r in spec['cases']:
        p=study/r['group']/'native'/f't{r["task"]:02d}_i17_fixed8.npz'
        if not p.exists():continue
        with np.load(p) as z:
            rows[str(r['task'])]=dict(reset=str(z['sim_digest']),camera=str(z['camera_digest']),
                proposal=hashlib.sha256(z['plans'][0].tobytes()).hexdigest(),
                controls8=hashlib.sha256(z['action'][:8].tobytes()).hexdigest(),raw=sha(p))
    if len(rows)!=72:return
    dest=root/'reference.json';payload=json.dumps(rows,sort_keys=True)
    if dest.exists() and dest.read_text()!=payload:raise ValueError('Initial observations or original cadence changed')
    dest.write_text(payload)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('stage',choices=['register','reference'])
    a=p.parse_args();(register if a.stage=='register' else references)(a.study)
