"""Measure source support, goal-specific visibility, and statistical ceilings under each match rule."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from grade import interval
from protocol import ROOT,digest,record


def physical_support(rs):
    labels=[f"{r['suite']}/{r['task']}" for r in rs]
    y=np.asarray([r['goals'] for r in rs]);a,b=y.T;dif=a-b;upper=np.maximum(a,b)
    g=lambda d: dict(total=int(d.sum()),per100=float(d.mean()*100),instruction_interval=interval(d,labels))
    return dict(n=len(rs),scenes=len({r['scene'] for r in rs}),instructions=len(set(labels)),
        earlier_success=int(a.sum()),later_success=int(b.sum()),earlier_only=int((dif>0).sum()),later_only=int((dif<0).sum()),
        earlier_minus_later=g(dif),oracle_vs_defer=g(upper-b),oracle_vs_earlier=g(upper-a),
        discordant=g(dif!=0),actual_controls=np.sum([r['steps'] for r in rs],axis=0).tolist(),
        paid_plans=np.sum([r['calls'] for r in rs],axis=0).tolist(),shadow_plans=np.sum([r['shadows'] for r in rs],axis=0).tolist())


def summarize(path):
    cases=json.loads((path/'cases.json').read_text())
    groups={'all':cases}
    for group in ('split','stratum','suite','reason'):
        for key in sorted({r[group] for r in cases}):
            groups[group+'/'+key]=[r for r in cases if r[group]==key]
    out={}
    for k,rows in groups.items():
        masks=dict(enrolled=rows,strict=[r for r in rows if r['eligible']],
                   matched_solver_controls_and_final_inputs=[r for r in rows if r['fork']>=0 and
                        not(set(r['diffs'])-{'front_hash','wrist_hash'})])
        out[k]=dict(enrolled=len(rows),never_reached=sum(r['fork']<0 for r in rows),strict=sum(r['eligible'] for r in rows),
                    mismatches=dict(Counter(key for row in rows for key in row['diffs'])),
                    supports={s:physical_support(rs) for s,rs in masks.items() if rs})
    record(path/'physical_support.json',dict(source=digest(path/'cases.json'),groups=out))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.folder)['all'],indent=2))
