"""Quantify how the paid query calendar changes the lifetime of a care intervention."""
import json
import numpy as np
from register import ROOT,SEEDS,seal,sha


def measure(seed):
    data={}
    for m in ('uniform','weighted'):
        for clock in ('fixed','geom'):
            tag=f'{clock}-{m}{seed}'
            pp=sorted((ROOT/'learned/branches').glob('*_'+tag+'.npz'));assert len(pp)==80
            rows=[]
            for p in pp:
                with np.load(p)as z:
                    n=int(z['steps']);calls=z['launch']
                    for i in np.flatnonzero(z['choice']>0):
                        later=calls[calls>i];end=int(later[0])if len(later)else n
                        rows.append(dict(id=str(z['id']),tick=int(i),choice=int(z['choice'][i]),wall_age=int(i-calls[calls<=i][-1]),
                            remaining_controls=int(end-i),pulse_ticks=min(4,int(end-i)),terminal=not len(later)))
            span=np.asarray([r['remaining_controls']for r in rows])
            data[tag]=dict(pulses=len(rows),truncated_by_query=sum(r['remaining_controls']<4 and not r['terminal']for r in rows),
                ended_early=sum(r['remaining_controls']<4 and r['terminal']for r in rows),reached_longer_than_any_source_span=int((span>7).sum()),
                remaining_controls_median=float(np.median(span))if len(rows)else None,total_affected_window=int(span.sum()),
                controls_in_non_unit_pulse=sum(r['pulse_ticks']for r in rows),rows=rows)
    seal(ROOT/f'query_exposure_seed{seed}.json',dict(seed=seed,source='Source rate forks occurred at wall ages3..5 in fixed ten. Before early task termination the next actual query therefore arrived 5..7 native controls after the first changed action. The phase offset persists after the pulse and is reset by the next query.',data=data))
    return data

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);a=p.parse_args()
    d=measure(a.seed)
    print({k:{f:r[f]for f in ('pulses','truncated_by_query','reached_longer_than_any_source_span','remaining_controls_median')}for k,r in d.items()})
