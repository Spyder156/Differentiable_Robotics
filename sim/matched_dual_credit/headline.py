"""Report complete, protocol-matched native timing comparisons for the central reader."""
import argparse
from collections import Counter
import json
from pathlib import Path
from protocol import sha, write


def load(p):
    return json.loads(p.read_text()) if p.is_file() else None


def partition(rows):
    counts = Counter(tuple(r['goals']) for r in rows)
    return dict(starts=len(rows), eligible=sum(r['exact'] and r['fork']>=0 for r in rows),
                exact_pre_fork=sum(r['exact'] for r in rows), before_fork=sum(r['pre_fork'] for r in rows),
                now=sum(r['goals'][0] for r in rows), wait=sum(r['goals'][1] for r in rows),
                now_only=counts[1,0], wait_only=counts[0,1], both=counts[1,1], neither=counts[0,0],
                calls=[sum(r['calls'][i] for r in rows) for i in (0,1)],
                controls=[sum(r['steps'][i] for r in rows) for i in (0,1)],
                non_tie_instructions=len({(r['suite'],r['task']) for r in rows if r['goals'][0]!=r['goals'][1]}))


def build(root):
    source=load(root/'primary/source.json')
    if not source:raise FileNotFoundError(root/'primary/source.json')
    rows=source['rows']
    data=dict(source_actors=1,fit_layouts=[17,36],validation_layouts=[7],deployment_layouts=[12,42],
              source={},fork_cause={},updates={},same_motor_native={},own_motor={},released_files={})
    for split in ('all','fit','validation'):
        data['source'][split]=partition([r for r in rows if split=='all' or r['split']==split])
    for cause in sorted(set(r['cause'] for r in rows)):
        data['fork_cause'][cause]=partition([r for r in rows if r['cause']==cause])
    for mode in ('direct','turn'):
        for category,folder,tag in [('updates',root/'primary','reward_fixed_'+mode+'_11'),
                                    ('own_motor',root/'own'/mode/'primary','reward_own_'+mode+'_11')]:
            m=load(folder/'models'/(tag+'.json'))
            if not m:continue
            d={k:m[k] for k in ('sha256','selected','trainable','identical_motor','frozen_motor_sha256','gradient_first_step','choice_changed_from_initial','analytic_reward_gradient_max_error','initial_offset')}
            for split in ('fit','validation'):
                d[split]={k:v for k,v in m[split].items() if k!='logit'}
            if category=='own_motor':
                r=load(folder/'source.json')['rows']
                d['source']=dict(fit=partition([i for i in r if i['split']=='fit']),validation=partition([i for i in r if i['split']=='validation']))
            data[category][mode]=d
    audit=load(root/'target_audit.json') or {}
    for wave,g in audit.get('matched',{}).items():
        if not wave.startswith(('native_reward/','forced_full_native_reward/','own_return_')):continue
        data['same_motor_native'][wave]={}
        for tier,y in g.items():
            data['same_motor_native'][wave][tier]=dict(arms={k:{f:v[f] for f in ('n','solved','controls','nominal_queries','queries_per_100_controls','complete_20_blocks','median_second')} for k,v in y['totals'].items()}, paired=y['paired'])
    data['registered_fresh_single_forks']=(load(root/'blind_forks/scores.json') or {}).get('groups')
    extension=load(root/'blind_extension/scores.json')
    data['fresh_single_fork_extension']=extension.get('groups') if extension else None
    original=load(root/'blind_forks/scores.json')
    if extension and original:
        both=original['rows']+extension['rows']
        assert len(both)==len({r['id'] for r in both})
        data['all_fresh_forks_descriptive']={}
        for tier,rs in [('all',both),('familiar',[r for r in both if r['suite']!='10']),('withheld_long',[r for r in both if r['suite']=='10'])]:
            data['all_fresh_forks_descriptive'][tier]=dict(n=len(rs),eligible=sum(r['eligible'] for r in rs),
                now=sum(r['goals']['now'] for r in rs),wait=sum(r['goals']['wait'] for r in rs),
                now_only=sum(r['goals']['now']>r['goals']['wait'] for r in rs),wait_only=sum(r['goals']['now']<r['goals']['wait'] for r in rs),
                decisions={m:dict(early=sum(r['choices'][m]['now'] for r in rs),solved=sum(r['choices'][m]['goal'] for r in rs)) for m in rs[0]['choices']})

    for p in (root/'protocol.json',root/'primary/source.json',root/'primary/models/decision_lock.json',root/'target_audit.json',root/'blind_forks/scores.json',root/'blind_extension/scores.json'):
        if p.is_file():data['released_files'][str(p.relative_to(root))]=sha(p)
    write(root/'headline.json',data)
    print({s:(r['now'],r['wait'],r['now_only'],r['wait_only']) for s,r in data['source'].items()},
          {k:v['selected'] for k,v in data['updates'].items()},list(data['same_motor_native']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
