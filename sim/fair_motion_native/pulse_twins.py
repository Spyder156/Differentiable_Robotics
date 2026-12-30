"""Verify the opposite displacement test before any different camera could be consumed."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit import first,write


def compare(own,opposite,recipient):
    with np.load(own) as a,np.load(opposite) as b,np.load(recipient) as c:
        assert str(a['id'])==str(c['id'])
        assert int(a['init'])==int(b['init']) and float(a['dy'])==-float(b['dy'])
        assert np.array_equal(a['start'],b['start']) and np.array_equal(a['start'],c['start'])
        pre=min(23,int(a['steps']),int(b['steps']),int(c['steps']))
        def events(tape):
            return np.isin(np.arange(pre),tape['launch'])
        def pair(x,y):
            return {k:first(x[k][:pre],y[k][:pre]) for k in ('img','wrist_img','q','prev','a','front_tokens','wrist_tokens','state')}
        return dict(id=str(a['id']),opposite_source=str(b['id']),prefix_controls=pre,
                    first_own_vs_opposite_source=pair(a,b),first_own_vs_opposite_timing=pair(a,c),
                    earlier_source_launch_difference=first(events(a),events(b)),earlier_recipient_launch_difference=first(events(a),events(c)),
                    goals=[bool(a['success']),bool(c['success'])],signs=[float(a['dy']),float(b['dy'])],
                    named_target=json.loads(str(a['shift']))['target'])


def report(root):
    groups={}
    for folder in root.rglob('stress'):
        for stage in folder.iterdir():
            records=[]
            for path in sorted(stage.glob('trials/turn_11_opposite/*.npz')):
                cache=stage/'opposite_prefixes'/(path.stem+'.json')
                if cache.exists():
                    record=json.loads(cache.read_text())
                else:
                    stem,sign=path.stem.rsplit('_',1);other=stem+{'ypos':'_yneg','yneg':'_ypos'}[sign]
                    live=stage/'trials/turn_11_live'
                    record=compare(live/(path.stem+'.npz'),live/(other+'.npz'),path)
                    write(cache,record)
                records.append(record)
            if records:
                stats=dict(cases=len(records),pre_pulse_source_time_mismatches=sum(r['earlier_source_launch_difference'] is not None for r in records),
                           pre_pulse_recipient_time_mismatches=sum(r['earlier_recipient_launch_difference'] is not None for r in records))
                for name in ('first_own_vs_opposite_source','first_own_vs_opposite_timing'):
                    stats[name]={k:sum(r[name][k] is not None for r in records) for k in records[0][name]}
                groups[str(stage.relative_to(root))]=dict(**stats,records=records)
    write(root/'opposite_displacement_parity.json',dict(interpretation='All three trajectories start on the same physical layout. Source A uses its live clock under one real pulse. Source B uses its live clock with the opposite real pulse. C receives B’s clock while experiencing A’s pulse. The earliest possible observation of the shift is tick23. Image hashes are exact, stored visual features are FP16, and applied actions and state are native precision.',cohorts=groups))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
