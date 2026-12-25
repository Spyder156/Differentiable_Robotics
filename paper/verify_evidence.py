"""Verify extracted study files and recompute the headline grasp result with standard Python."""
import hashlib
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def check_packet(root):
    manifest=json.loads((root/'checksums.json').read_text())
    for name,expected in manifest.items():
        observed=hashlib.sha256((root/name).read_bytes()).hexdigest()
        if observed!=expected:raise ValueError(f'File differs from the packet manifest: {name}')
    folder=root/'evidence/grasp'
    branches={}
    for row in read_rows(folder/'native_outcomes.jsonl'):
        key=(row['id'],bool(row['replan']))
        if key in branches:raise ValueError('Repeated native branch')
        branches[key]=row
    ids=sorted({k for k,_ in branches})
    if len(ids)!=96 or len(branches)!=192:raise ValueError('Incomplete grasp panel')
    for k in ids:
        if branches[k,False]['verified_fork']!=branches[k,True]['verified_fork']:raise ValueError('Mismatched fork')
    scores={}
    for mode in ('geometry','detached','value'):
        rows=read_rows(folder/f'inertia_{mode}_both_test.jsonl')
        if {r['id'] for r in rows}!=set(ids):raise ValueError('Different scored trial set')
        order=sorted(rows,key=lambda r:-r['score'])
        if order[47]['score']==order[48]['score']:raise ValueError('Boundary tie needs the original tie-break rule')
        calls={r['id'] for r in order[:48]}
        scores[mode]=sum(branches[i,i in calls]['success'] for i in ids)
    if scores!={'geometry':69,'detached':51,'value':71}:raise ValueError('Central equal-budget result differs')
    print(f'{len(manifest)} files verified against SHA-256 checksums.')
    print('96 matching native simulator starts. At 48 retries: learned turn 69, blocked credit 51, direct gate 71.')
    r=json.loads((root/'evidence/grasp/outcomes.json').read_text())
    calibrated={d['policy']:(d['successful'],d['calls']) for d in r['results'] if d['mode']=='calibrated' and d['budget']==.5}
    print('Source-calibrated online thresholds (successes, retries):',
          {k:calibrated['inertia_'+k+'_both'] for k in ('geometry','detached','value')})
    compare=root/'evidence/multichunk/foundation/analysis/metrics.json'
    if compare.exists():
        j=json.loads(compare.read_text())
        if j.get('completed')==32:
            print('Frozen π0.5 motor, 32 paired starts:',{k:r['successes'] for k,r in j['overall'].items()})
    full=root/'evidence/full_transfer/combined.json'
    if full.exists():
        j=json.loads(full.read_text())
        print('All 72 new instructions:',{k:(d['success'],j['paired_starts']) for k,d in j['arms'].items()})


if __name__=='__main__':
    check_packet(Path(__file__).resolve().parent)
