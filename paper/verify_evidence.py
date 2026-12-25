"""Verify extracted study files and recompute the headline grasp result with standard Python."""
import hashlib
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def verify_transfer(root):
    folder=root/'evidence/full_transfer'
    if not (folder/'combined.json').exists():
        return
    combined=json.loads((folder/'combined.json').read_text())
    traces=read_rows(folder/'traces.jsonl')
    modes=('geometry','free','fixed8')
    pairs={}
    for r in traces:
        pair=pairs.setdefault((r['instruction'],r['init']),{})
        if r['mode'] in pair:
            raise ValueError('Duplicate motor trace')
        cuts=r['cuts']
        if not cuts or cuts[0]!=0 or cuts!=sorted(set(cuts)) or cuts[-1]>=r['steps']:
            raise ValueError('Invalid timing trace')
        for base in range(0,r['steps']-15,16):
            chunk=[c-base for c in cuts if base<=c<base+16]
            if len(chunk)!=2 or chunk[0]!=0 or chunk[1] not in range(6,11):
                raise ValueError('Paired planning budget differs')
        if r['mode']=='fixed8' and cuts!=list(range(0,r['steps'],8)):
            raise ValueError('Fixed reference schedule differs')
        pair[r['mode']]=r
    if len(pairs)!=combined['paired_starts'] or len({t for t,_ in pairs})!=72:
        raise ValueError('Transfer cohort incomplete')
    totals={mode:{'steps':0,'calls':0,'success':0} for mode in modes}
    wins={mode:[0,0] for mode in ('free','fixed8')}
    distribution=[0,0,0,0]
    for pair in pairs.values():
        if set(pair)!=set(modes) or any(len({r[k] for r in pair.values()})!=1
                                        for k in ('first_plan','reset','observation','worker','task','scene')):
            raise ValueError('Common reset, motor plan or comparison arm differs')
        distribution[sum(int(r['success']) for r in pair.values())]+=1
        for mode,r in pair.items():
            totals[mode]['steps']+=r['steps']
            totals[mode]['calls']+=len(r['cuts'])
            totals[mode]['success']+=r['success']
            if mode in wins:
                d=pair['geometry']['success']-r['success']
                wins[mode][0]+=int(d>0)
                wins[mode][1]+=int(d<0)
    if totals!=combined['arms']:
        raise ValueError('Headline transfer totals differ from trace ledger')
    if 'agreement' in combined:
        a,b,c,d=distribution
        if combined['agreement']!=dict(all_failed=a,all_solved=d,mixed=b+c,any_solved=b+c+d):
            raise ValueError('Three-policy terminal agreement differs from individual traces')
    for mode,pair in wins.items():
        c=combined['contrasts'][mode]['success']
        if pair!=[c['geometry_higher'],c['control_higher']]:
            raise ValueError('Paired transfer win/loss result differs')
    print('All 72 instructions, verified paired native trajectories:',len(traces),totals)
    print('Learned turns, paired wins and losses:',wins)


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
    frozen=json.loads((folder/'freeze.json').read_text())
    ledger=folder/'decisions.jsonl'
    if hashlib.sha256(ledger.read_bytes()).hexdigest()!=frozen['decisions_sha256']:
        raise ValueError('Frozen online gate decisions changed')
    online={}
    decisions=read_rows(ledger)
    for mode in ('geometry','detached','value'):
        name='inertia_'+mode+'_both'
        chosen={v['id']:v['replan'] for v in decisions if v['policy']==name and v['mode']=='calibrated' and v['budget']==.5}
        if set(chosen)!=set(ids):
            raise ValueError('Calibrated trial population differs')
        online[mode]=(sum(branches[i,chosen[i]]['success'] for i in ids),sum(chosen.values()))
        if online[mode]!=calibrated[name]:
            raise ValueError('Native online threshold outcomes differ from report')
    print('Source-calibrated online thresholds (successes, retries):',online)
    compare=root/'evidence/multichunk/foundation/analysis/metrics.json'
    if compare.exists():
        j=json.loads(compare.read_text())
        if j.get('completed')==32:
            print('Frozen π0.5 motor, 32 paired starts:',{k:r['successes'] for k,r in j['overall'].items()})
    verify_transfer(root)


if __name__=='__main__':
    check_packet(Path(__file__).resolve().parent)
