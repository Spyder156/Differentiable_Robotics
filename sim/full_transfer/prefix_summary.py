"""Summarize matched camera-prefix replays without replacing the original transfer results."""
import argparse
import json
from pathlib import Path


def run(study):
    root=study/'shared_prefix';selection=root/'selection.json'
    if not selection.exists():return
    plan=json.loads(selection.read_text());complete=[]
    for x in plan['rows']:
        stem=f'{x["worker"]}_t{x["task"]:02d}_i{x["init"]:02d}_{x["control"]}'
        out=root/'native'/(stem+'.json')
        if not out.exists():continue
        r=json.loads(out.read_text())
        if r['row']!=x:raise ValueError('Replay assigned to a different case')
        original=json.loads((study/'full_transfer/combined.json').read_text())
        row=next(v for v in original['rows'] if (v['worker'],v['task'],v['init'])==(x['worker'],x['task'],x['init']))
        m=x['control'];d=row['geometry']['success']-row[m]['success'];new=r['success']['geometry']-r['success'][m]
        complete.append(dict(task=x['task'],init=x['init'],group=x['worker'],category=x['category'],control=m,old_delta=d,
                         new_delta=new,original_success=[row['geometry']['success'],row[m]['success']],
                         replay_success=[r['success']['geometry'],r['success'][m]],fork=r['fork']))
    groups={}
    for m in ('free','fixed8'):
        for label in ('flagged','control'):
            grp=[r for r in complete if r['control']==m and r['category']==label]
            groups[m+'_'+label]=dict(n=len(grp),paired_outcomes_reproduced=sum(r['original_success']==r['replay_success'] for r in grp),
                                      original_net=sum(r['old_delta'] for r in grp),replayed_net=sum(r['new_delta'] for r in grp))
    out=root/'results.json';tmp=out.with_suffix('.part')
    tmp.write_text(json.dumps(dict(waves=plan['waves'],assigned=len(plan['rows']),completed=len(complete),groups=groups,rows=complete),indent=2))
    tmp.replace(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();run(a.study)
