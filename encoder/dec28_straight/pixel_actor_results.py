"""Paired evaluation for the actual DINO-block-to-ACT experiment."""
import argparse
import json
from pathlib import Path

import numpy as np


VARIANTS = ('initial', 'frozen_signed', 'train_signed', 'frozen_stopped',
            'train_stopped', 'frozen_direct', 'train_direct')


def read(path):
    return json.loads(path.read_text())


def interval(task_values):
    values = np.asarray(task_values)
    rng = np.random.default_rng(213445)
    draws = rng.integers(len(values), size=(20000, len(values)))
    return dict(mean=float(values.mean()), task_interval=np.percentile(
        values[draws].mean(1), [2.5, 97.5]).tolist(), task_count=len(values))


def offline(root):
    frozen = read(root/'freeze.json')
    assert set(frozen) == set(VARIANTS)
    policies, paired, audits = {}, {}, {}
    for variant in VARIANTS:
        weight = read(root/'models'/(variant+'.json'))
        assert weight['sha256'] == frozen[variant]
        scored = read(root/(variant+'_test.json'))
        assert scored['count'] == 379 and len(scored['rows']) == 379
        group = {}
        for row in scored['rows']:
            group.setdefault(row['task'], []).append(row)
        assert len(group) == 10
        means = {key: np.array([np.mean([r[key] for r in records])
                               for _,records in sorted(group.items())])
                 for key in ('chosen', 'fixed', 'retention', 'phase')}
        policies[variant] = dict(**{k:interval(v) for k,v in means.items()},
                                 chosen_minus_fixed=interval(means['chosen']-means['fixed']),
                                 scene_rank=scored['rank'], source_demos=weight['seen_source_demos'],
                                 threshold=scored['threshold'], timing=weight['timing'])
        paired[variant] = means
        audits[variant] = weight['gradient_after']
    contrasts = {}
    for a,b in [('train_signed','frozen_signed'), ('train_signed','train_stopped'),
                ('train_signed','train_direct'), ('frozen_signed','frozen_stopped'),
                ('train_direct','frozen_direct'), ('train_signed','initial')]:
        contrasts[a+' minus '+b] = {k:interval(paired[a][k]-paired[b][k])
                                    for k in ('chosen','fixed','retention')}
    return dict(policies=policies, contrasts=contrasts, gradients=audits)


def native(root, require_all):
    records, fingerprints, panels = {}, {}, {}
    phase_histograms = {}
    for v in ('legacy',)+VARIANTS:
        folder = root/'native'/v
        if not (folder/'verified.json').exists():
            if require_all:raise FileNotFoundError(folder/'verified.json')
            continue
        schedules = {}
        for file in sorted(folder.glob('*/*.npz')):
            with np.load(file) as data:
                k = (str(data['suite']),int(data['task']),int(data['init']))
                name = str(data['kind'])
                histogram=phase_histograms.setdefault(v,{}).setdefault(name,{str(t):0 for t in range(6,15)})
                for block_start in range(0, (int(data['steps'])//20)*20, 20):
                    calls=data['calls'];phases=calls[(calls>=block_start)&(calls<block_start+20)]-block_start
                    assert len(phases)==2 and phases[0]==0 and 6<=phases[1]<=14
                    histogram[str(int(phases[1]))]+=1
                fingerprint = (str(data['reset']),str(data['camera']))
                assert fingerprints.setdefault(k,fingerprint) == fingerprint,(v,k)
                schedules.setdefault(name,{})[k] = (
                    int(data['success']), len(data['calls']), int(data['steps']))
        assert len(schedules)==2 and all(len(rows)==16 for rows in schedules.values())
        records[v] = schedules
        panels[v] = {}
        for name,rows in schedules.items():
            panels[v][name] = {}
            for subset in ('familiar','long'):
                selected = [r for k,r in rows.items() if (k[0]=='10')==(subset=='long')]
                panels[v][name][subset] = dict(success=sum(r[0] for r in selected),
                    episodes=len(selected), calls=sum(r[1] for r in selected),
                    control_ticks=sum(r[2] for r in selected))
    suite_counts={}
    for name,schedules in records.items():
        suite_counts[name]={}
        for clock,rows in schedules.items():
            suite_counts[name][clock]={suite:sum(value[0] for key,value in rows.items() if key[0]==suite) for suite in sorted({key[0] for key in rows})}
    comparisons={}
    for v,schedules in records.items():
        method = next(s for s in schedules if s!='fixed')
        comps=[(v,method,v,'fixed')]
        if v.startswith('train_'):
            f='frozen_'+v.split('_',1)[1]
            if f in records:comps.append((v,method,f,method))
        if v=='train_signed' and 'train_stopped' in records:
            comps.append((v,method,'train_stopped','signed'))
        if v=='train_signed' and 'train_direct' in records:
            comps.append((v,method,'train_direct','direct'))
        for v1,s1,v2,s2 in comps:
            d1,d2=records[v1][s1],records[v2][s2]
            out={}
            for subset in ('familiar','long'):
                pairs=[(k,d1[k][0],d2[k][0]) for k in sorted(d1) if (k[0]=='10')==(subset=='long')]
                tasks=sorted(set(k[:2] for k,_,_ in pairs))
                estimates=[np.mean([a-b for k,a,b in pairs if k[:2]==t]) for t in tasks]
                out[subset]=dict(wins=sum(a>b for _,a,b in pairs),losses=sum(a<b for _,a,b in pairs),**interval(estimates))
            comparisons[f'{v1}/{s1} minus {v2}/{s2}']=out
    return dict(complete=len(records)==8,starts=len(fingerprints),
                episodes=32*len(records),policies=panels,suite_counts=suite_counts,second_call_phases=phase_histograms,comparisons=comparisons)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--complete',action='store_true')
    args=p.parse_args();out=args.root/'pixel_actor'
    payload=dict(native=native(out,args.complete))
    if all((out/(v+'_test.json')).is_file() for v in VARIANTS):payload['offline']=offline(out)
    elif args.complete:raise FileNotFoundError('seven test score files')
    tmp=out/'summary.pending';tmp.write_text(json.dumps(payload,indent=2,allow_nan=False));tmp.replace(out/'summary.json')
    print({k:v for k,v in payload['native'].items() if k in ('complete','starts','episodes')})
if __name__=='__main__':main()

