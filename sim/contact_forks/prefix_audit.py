"""Check matched pre-intervention actions across the two sampling studies on different workers."""
import argparse
import json
from pathlib import Path
import numpy as np


def check(study):
    event=study/'contact_forks';original=study/'foundation_outcomes'
    spec=json.loads((original/'protocol.json').read_text())
    if not all((event/'pairs'/(r['key']+'.npz')).is_file() for r in spec['pairs']):return
    rows=[]
    for r in spec['pairs']:
        key=r['key']+'.npz'
        with np.load(event/'pairs'/key) as a,np.load(original/'pairs'/key) as b:
            if str(a['reset'])!=str(b['reset']):raise ValueError('Reset physics changed between collections')
            sides=[]
            for j in range(2):
                x=a['action'+str(j)];y=b['action'+str(j)];length=min(len(x),len(y))
                clocks=set(a['cuts'+str(j)].tolist()).symmetric_difference(b['cuts'+str(j)].tolist())
                first=min((v for v in clocks if v<length),default=length)
                delta=np.abs(x[:first]-y[:first])
                sides.append(dict(common=first,exact=bool(np.array_equal(x[:first],y[:first])),
                                  max_abs=float(delta.max()) if first else 0.,
                                  initial8=bool(np.array_equal(x[:8],y[:8]))))
            rows.append(dict(key=r['key'],split=r['split'],sides=sides))
    totals={s:dict(cases=sum(r['split']==s for r in rows),
                   exact=sum(all(x['exact'] for x in r['sides']) for r in rows if r['split']==s),
                   same_initial8=sum(all(x['initial8'] for x in r['sides']) for r in rows if r['split']==s))
            for s in ('train','calibration','gate_heldout','motor_known_long')}
    out=event/'prefix_audit.json'
    out.write_text(json.dumps(dict(totals=totals,rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();check(a.study)
