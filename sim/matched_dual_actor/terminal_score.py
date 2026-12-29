"""Join immutable single-opportunity clock choices to released whole-task native futures."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(directory, goals_path):
    protocol=json.loads((directory/'protocol.json').read_text())
    lock=json.loads((directory/'decision_lock.json').read_text())
    assert sha(directory/'decisions.json')==lock['decisions_sha256']
    choices={row['id']:row for row in json.loads((directory/'decisions.json').read_text())['rows']}
    assert list(choices)==lock['ids']
    goals=json.loads(goals_path.read_text())
    assert isinstance(goals,dict)
    if 'goals' in goals:goals=goals['goals']
    assert set(choices)<=set(goals)
    for key,row in goals.items():assert row['now'] in (0,1) and row['wait'] in (0,1)
    for key in set(goals)-set(choices):
        assert goals[key]['now']==goals[key]['wait'],'An unreached decision point cannot distinguish physical branches'
    ids=sorted(goals)
    methods=list(next(iter(choices.values()))['choices']) if choices else []
    out={}
    for meth in methods+['always_now','always_wait','oracle']:
        by={}
        for i in ids:
            g=goals[i]
            if i not in choices:take='wait'
            elif meth in ('always_now','always_wait'):take=meth[7:]
            elif meth=='oracle':take='now' if g['now']>g['wait'] else 'wait'
            else:take=choices[i]['choices'][meth]
            by[i]=dict(choose=take,goal=g[take],informative=g['now']!=g['wait'],
                       eligible=i in choices,source_excluded=i.startswith('10_'))
        summary={}
        for group,rows in [('all',list(by.values())),('familiar',[r for r in by.values() if not r['source_excluded']]),
                           ('withheld_long',[r for r in by.values() if r['source_excluded']])]:
            summary[group]=dict(n=len(rows),goals=sum(r['goal']for r in rows),
                eligible=sum(r['eligible']for r in rows),now=sum(r['choose']=='now' for r in rows if r['eligible']),
                informative=sum(r['informative']for r in rows),
                helpful_decisions=sum(r['goal']for r in rows if r['informative']))
        out[meth]=dict(summary=summary,rows=by)
    comparisons={}
    for m in ('direct','turn'):
        for suffix in ('','_final100'):
            a='observer_'+m+suffix;b='readout_'+m+suffix
            if a not in out or b not in out:continue
            x=np.array([out[a]['rows'][k]['goal']-out[b]['rows'][k]['goal']for k in ids])
            rng=np.random.default_rng(22491);bs=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
            comparisons[a+'_minus_'+b]=dict(native_starts=len(ids),wins=int((x>0).sum()),losses=int((x<0).sum()),
                risk_difference=float(x.mean()),resampled_init23_task_interval=np.quantile(bs,[.025,.975]).tolist())
    result=dict(protocol_sha256=sha(directory/'protocol.json'),decision_sha256=lock['decisions_sha256'],native_sha256=sha(goals_path),
                description=protocol['interpretation'],eligible=len(choices),native_starts=len(ids),methods=out,comparisons=comparisons)
    (directory/'native_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('native_goals',type=Path);a=p.parse_args();score(a.directory,a.native_goals)
