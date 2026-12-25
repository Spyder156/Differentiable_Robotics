"""Specify both native cohorts before running any plan-only policy on these starts."""
import argparse
import hashlib
import json
from pathlib import Path


def register(root,source,cohort):
    original=json.loads((source/'protocol.json').read_text());p=dict(original)
    p['modes']=['valley','direction','plan_only','fixed8']
    if cohort=='new':
        p['native_panel']=[r for r in original['native_panel'] if r['init']==17]
    p['parent_protocol']=hashlib.sha256((source/'protocol.json').read_bytes()).hexdigest()
    p['placement']='The first real motor query fixes the second query time using only its first plan.'
    p['report']='Compare all three source-calibrated methods to the independently repeated fixed8 clock, and verify cross-worker fixed8 actions before comparing original learned clocks.'
    p['design']=hashlib.sha256((root/'code/README.md').read_bytes()).hexdigest()
    val=json.dumps(p,sort_keys=True);f=root/'protocol.json'
    if f.exists() and f.read_text()!=val:raise ValueError('Native plan-only registration changed')
    f.write_text(val)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('source',type=Path);p.add_argument('cohort',choices=['long','new'])
    a=p.parse_args();register(a.root,a.source,a.cohort)
