"""Compare three independently trained motors under a shared periodic deployment."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from audit_time import write
from score_time import read
from score_fresh import bootstrap,command_prefix
from score_common import compare

def load(p):
    return json.loads(p.read_text())

def main(base):
    root=base/'direct_fixed';spec=load(root/'protocol.json');exposure=load(base/'fresh_replication/roster.json')
    strictly_fresh={(v['suite'],v['task']) for v in exposure['detail'] if not v['selected_prior_studies']}
    assert len(strictly_fresh)==35
    populations={};all_audits=[];trials=[]
    for cohort,cases in spec['cases'].items():
        store={}
        templates={'direct_fixed':root/f'native/{cohort}/physical_direct_{{}}_fixed'}
        if cohort=='fresh':
            templates.update(geometry_fixed=base/'fresh_replication/native/turn_trained_fixed_{}',fixed_fixed=base/'fresh_replication/native/fixed_trained_fixed_{}')
        else:
            templates.update(geometry_fixed=base/'native/physical_turn_{}_fixed',fixed_fixed=base/'native/physical_fixed_{}_fixed',direct_online=base/'native/physical_direct_{}_dynamic')
        for case in cases:
            suite,t,i=case['suite'],case['task'],case['init'];name=f'{suite}_t{t:02d}_i{i:02d}';task=f'{suite}/{t:02d}'
            for seed in spec['seeds']:
                entry={}
                for label,template in templates.items():
                    path=Path(str(template).format(seed))/(name+'.npz');v=read(path)
                    assert v['task']==task and v['init']==i
                    entry[label]=(path,v)
                    if label=='direct_fixed':
                        trials.append(dict(cohort=cohort,case=name,task=task,init=i,seed=seed,retained_in_strict_35=cohort=='fresh' and (suite,t) in strictly_fresh,
                            success=int(v['goal']),sustained_target_lift=int(v['held']),lift_eligible=int(v['has_moveable_target']),applied_commands=v['actions'],planner_calls=v['calls'],checkpoint=v['weight'],trace=str(path.relative_to(root))))
                store[name,seed]=(task,entry)
        comparisons={'geometry_training_vs_direct_training':('geometry_fixed','direct_fixed'),'direct_training_vs_fixed_training':('direct_fixed','fixed_fixed'),'geometry_training_vs_fixed_training':('geometry_fixed','fixed_fixed')}
        if cohort=='main':comparisons['direct_online_vs_its_fixed_six']=('direct_online','direct_fixed')
        checks={}
        for key,(left,right) in comparisons.items():
            for (name,seed),(task,entry) in store.items():
                with np.load(entry[left][0]) as a,np.load(entry[right][0]) as b:
                    ev=command_prefix(a,b)
                    assert int(a['init'])==int(b['init'])
                    for label,v in ((left,a),(right,b)):
                        if label!='direct_online':assert np.array_equal(v['launch'],np.arange(0,int(v['steps']),6))
                    match=all(ev['same_start_components']) and ev['first_q_mismatch'] is None and ev['first_exterior_mismatch'] is None
                    if left=='direct_online':
                        assert str(a['checkpoint'])==str(b['checkpoint'])
                        e=compare(a,b)
                        match=match and e['exact_commands'] and e['first_premature_q'] is None and e['first_premature_camera'] is None
                        ev['launch_prefix']=e
                    checks[(key,name,seed)]=match
                    all_audits.append(dict(cohort=cohort,contrast=key,case=name,seed=seed,exact_prefix=match,**ev))
        groups={'main_80':cases} if cohort=='main' else {'strictly_fresh_35':[c for c in cases if (c['suite'],c['task']) in strictly_fresh],'all_40':cases}
        for population,cs in groups.items():
            names={f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}" for c in cs}
            entries=[(name,seed,task,entry) for (name,seed),(task,entry) in store.items() if name in names]
            report={}
            for key,(left,right) in comparisons.items():
                goal=[];held=[];matched=[]
                for name,seed,task,entry in entries:
                    a=entry[left][1];b=entry[right][1];row=(task,seed,a['goal'],b['goal']);goal.append(row)
                    assert a['has_moveable_target']==b['has_moveable_target']
                    if a['has_moveable_target']:held.append((task,seed,a['held'],b['held']))
                    if checks[key,name,seed]:matched.append(row)
                report[key]=dict(native_goal=bootstrap(goal),sustained_target_lift_eligible=bootstrap(held),exact_prefix_native_goal=bootstrap(matched),exact_prefix_count=len(matched),paired_native_rows=len(goal))
            rates={}
            for label in templates:
                rates[label]={}
                for scope in ('all','familiar','withheld'):
                    group=[(s,ep[label][1]) for _,s,t,ep in entries if scope=='all' or t.startswith('10/')==(scope=='withheld')]
                    rates[label][scope]=dict(n=len(group),goals=sum(v['goal'] for s,v in group),sustained_lifts=sum(v['held'] for s,v in group),eligible=sum(v['has_moveable_target'] for s,v in group),
                        applied_commands=sum(v['actions'] for s,v in group),planner_calls=sum(v['calls'] for s,v in group),by_seed={s:[sum(v['goal'] for k,v in group if k==s),sum(k==s for k,v in group)] for s in spec['seeds']})
            populations[population]=dict(physical_initializations=len(names),direct_fixed_native_episodes=len(entries),outcomes=rates,contrasts=report)
    assert len(trials)==360
    output=root/'native_trials.csv';tmp=output.with_suffix('.part')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(trials[0]));w.writeheader();w.writerows(trials)
    tmp.replace(output)
    write(root/'prefix_audit.json',all_audits)
    write(root/'published.json',dict(new_native_rows=len(trials),new_applied_commands=sum(v['applied_commands'] for v in trials),new_planner_calls=sum(v['planner_calls'] for v in trials),populations=populations,
        note='Fixed cadence is a deployment intervention; all three motors were fitted separately under matched camera, history, instruction, data, sampler and six-thousand-update budgets. The geometry and direct training objectives differ only in the form of boundary readout. Core native results and the pre-existing fresh three-way replication are unchanged. Five lower-certainty starts included only under all_40. Comparators reuse each corresponding physical execution, so only the direct-fixed rows count as new executions. Every source and case was registered before collecting this intervention.'))
if __name__=='__main__':main(Path(sys.argv[1]))
