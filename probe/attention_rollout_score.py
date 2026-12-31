"""Score every enrolled whole trajectory and pair methods by task and physical layout."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from attention_rollout_protocol import NATIVE, digest
from attention_rollout_publication import numbers, open_allowed, put


PRIMARY = ('stock','whole_11','repeat_22','repeat_33','budget','live')
INITIAL = ('initial','front0','wrist0','q0')
COST = ('steps','pi_calls','normal_queries','extra_queries','cached_passes','passes','inspections','total_recurrent_passes')


def scopes(r):
    yield 'all'
    yield 'suite_'+r['suite']
    if r['suite']=='10':
        yield 'long'
        yield 'held'
    elif r['task']<6:
        yield 'fit_instruction'
    else:
        yield 'held_short'
        yield 'held'


def endpoint(rows):
    total = {k:sum(r[k] for r in rows) for k in COST}
    return dict(n=len(rows),goals=sum(r['goal'] for r in rows),**total,
                pi_per100=100*total['pi_calls']/total['steps'],
                recurrent_per100=100*total['total_recurrent_passes']/total['steps'],
                full40=sum(r['steps']//40 for r in rows))


def boot(values, groups):
    groups, assignment=np.unique(groups,return_inverse=True)
    count=np.bincount(assignment)
    sums=np.bincount(assignment,weights=values)
    draws=np.random.default_rng(713291).integers(len(groups),size=(5000,len(groups)))
    return dict(estimate=float(np.mean(values)),task_cluster_95=np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist(),n_tasks=len(groups))


def contrast(left,right):
    assert len(left)==len(right)>0 and all(a['id']==b['id'] for a,b in zip(left,right))
    d=np.array([int(a['goal'])-int(b['goal']) for a,b in zip(left,right)])
    groups=[(r['suite']+'_'+str(r['task'])) for r in left]
    equality={key:sum(a[key]==b[key] for a,b in zip(left,right)) for key in INITIAL}
    return dict(n=len(d),left_goals=sum(a['goal'] for a in left),right_goals=sum(b['goal'] for b in right),
                gains=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),
                **boot(d,groups),initial_equality=equality,
                first_plans_identical=sum(a['first_proposal']==b['first_proposal'] for a,b in zip(left,right)),
                differing_initial_action_proposals=sum(a['first_motor']!=b['first_motor'] for a,b in zip(left,right)),
                delta_calls_per100=endpoint(left)['pi_per100']-endpoint(right)['pi_per100'],
                goal_differences=[dict(id=a['id'],left=int(a['goal']),right=int(b['goal'])) for a,b in zip(left,right) if a['goal']!=b['goal']])


def paired_records(rows,a,b):
    left={r['id']:r for r in rows if r['arm']==a};right={r['id']:r for r in rows if r['arm']==b}
    keys=sorted(set(left)&set(right))
    partitions=defaultdict(list)
    for k in keys:
        for scope in scopes(left[k]):
            partitions[scope].append(k)
    return {scope:contrast([left[k] for k in ids],[right[k] for k in ids]) for scope,ids in partitions.items()}


def run_group(name):
    manifest=NATIVE/'manifests'/f'{name}.json'; pack=json.loads(manifest.read_text())
    assert open_allowed('test'), 'Held decision locks are required'
    root=NATIVE/'raw'/name
    if len(list(root.glob('*.npz')))!=len(pack['jobs']):
        return
    out=NATIVE/'scores'/name
    if (out/'verified.json').exists():
        return json.loads((out/'cases.json').read_text())
    rows=[]
    for j in pack['jobs']:
        p=root/(j['case']['id']+'__'+j['arm']+'.npz')
        r=numbers(p)
        assert r['arm']==j['arm'] and r['id']==j['case']['id'] and r['producer']==pack['producer']
        assert r['model_sha']==pack['model_sha'].get(j['model'],'')
        with np.load(p) as z:
            assert str(z['protocol'])==pack['protocol']
            r.update(group=name,relative=str(p.relative_to(NATIVE)),first_proposal=digest(z['proposals'][0].tobytes()),
                     first_motor=digest(z['plans'][0].tobytes()),final_hash=str(z['end']),
                     full40_costs=[dict(pi=int(((z['pi_ticks']//40)==block).sum()),inspect=int(((z['inspect_ticks']//40)==block).sum()),
                                       refine=int(z['passes'][(z['plan_ticks']//40)==block].sum())) for block in range(r['steps']//40)])
        rows.append(r)
    groups=defaultdict(list)
    for r in rows:
        for scope in scopes(r):
            groups[r['arm']+'/'+scope].append(r)
    put(out/'cases.json',rows)
    put(out/'arms.json',{k:endpoint(v) for k,v in groups.items()})
    put(out/'verified.json',dict(physical_trajectories=len(rows),inputs_model=pack['model_sha'],
                                 manifest=digest(manifest.read_bytes()),cases=digest((out/'cases.json').read_bytes()),
                                 arms=digest((out/'arms.json').read_bytes())))
    return rows


def comparisons():
    pairs=[]
    for seed in (11,22,33):
        for family in ('one','two','shared'):
            for depth in (1,2):
                pairs.append((f'{family}{depth}_s{seed}','stock'))
            pairs.append((f'{family}2_s{seed}',f'{family}1_s{seed}'))
        pairs.extend((f'two{depth}_s{seed}',f'one{depth}_s{seed}') for depth in (1,2))
        pairs.extend((f'shared{depth}_s{seed}',f'two{depth}_s{seed}') for depth in (1,2))
    pairs.extend([('fixed10','fixed5'),('fixed8','fixed5'),('fixed10','fixed8'),('fixed8','two1_s11')])
    for action in ('extra_pass','refresh'):
        pairs.extend((a+'_'+action,b+'_'+action) for a,b in (('turn','direct'),('turn','schedule'),('direct','schedule')))
        pairs.extend((a+'_'+action,'fixed10') for a in ('turn','direct','schedule'))
    return pairs


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('groups',nargs='*',default=PRIMARY);ns=ap.parse_args()
    for name in ns.groups:
        if (NATIVE/'manifests'/f'{name}.json').exists():
            run_group(name)
    tables=[NATIVE/'scores'/g/'cases.json' for g in PRIMARY]
    if all(p.exists() for p in tables):
        rows=[r for file in tables for r in json.loads(file.read_text())]
        out={a+'__minus__'+b:paired_records(rows,a,b) for a,b in comparisons()}
        put(NATIVE/'scores/contrasts.json',out)
        print('physical primary/non-fork records',len(rows),'paired contrasts',len(out),flush=True)


if __name__=='__main__':
    main()
