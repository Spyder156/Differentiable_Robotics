"""Score held-out layouts with physical prefix checks and task-cluster uncertainty."""
import csv,json,sys
from pathlib import Path
import numpy as np
from audit_time import write
from score_time import paired,read
from score_common import compare,first_true
from reader_data import as_js,atlas

LABELS=['fixed_trained_fixed','turn_trained_fixed','turn_trained_online']
COMPARISONS={'online_vs_independent_fixed':(2,0),'training_at_identical_fixed_six':(1,0),'online_vs_same_motor_fixed_six':(2,1)}
def read_json(p):return json.loads(p.read_text())
def bootstrap(cases):
    return {k:paired([v for v in cases if k=='all' or v[0].startswith('10/')==(k=='withheld')]) for k in ['all','familiar','withheld']}

def command_prefix(a,b):
    n=min(len(a['a']),len(b['a']));mismatch=np.max(np.abs(a['a'][:n]-b['a'][:n]),axis=1);first=first_true(mismatch>0)
    before=n if first is None else first;observations=min(n,before+1)
    return dict(first_different_applied_command=first,identical_command_count_before_first_fork=before,required_equal_observations=observations,
                first_q_mismatch=first_true(np.any(a['q'][:observations]!=b['q'][:observations],axis=1)),
                first_exterior_mismatch=first_true(a['img'][:observations]!=b['img'][:observations]),
                same_start_components=np.equal(a['start'],b['start']).tolist(),max_first_command_delta=float(mismatch[0]))

def main(base):
    root=base/'fresh_replication';p=root/'protocol.json';spec=read_json(p);assert len(list((root/'native').glob('*/*.npz')))==360
    sr=read_json(root/'roster.json');assert sr['version']==2 and (root/'amendment_installed.json').is_file()
    exposure={(v['suite'],v['task']):v['selected_prior_studies'] for v in sr['detail']}
    strict_tasks={f'{suite}/{t:02d}' for (suite,t),prior in exposure.items() if not prior}
    assert len(strict_tasks)==35
    groups={};paths={};flat=[];gallery={};camera=base/'reader/fresh_replays';camera.mkdir(exist_ok=True,parents=True)
    for i,c in enumerate(spec['cases']):
        name=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}";gallery[name]={}
        for s in spec['seeds']:
            for arm in LABELS:
                path=root/'native'/f'{arm}_{s}'/(name+'.npz');v=read(path);assert v['task']==f"{c['suite']}/{c['task']:02d}" and v['init']==c['init']
                key=(s,name);groups.setdefault(arm,{})[key]=v;paths[(arm,s,name)]=path
                flat.append(dict(arm=arm,seed=s,case=name,strictly_fresh=int(not exposure[c['suite'],c['task']]),prior_study_count=len(exposure[c['suite'],c['task']]),suite=c['suite'],task=c['task'],init=c['init'],goal=int(v['goal']),eligible=int(v['has_moveable_target']),sustained_target_lift=int(v['held']),steps=v['actions'],planner_calls=v['calls'],mixer_windows=v['mixer_windows'],initial_sim=v['start'][0],initial_rgb=v['start'][1],initial_wrist=v['start'][2],initial_q=v['start'][3],raw_trace=str(path.relative_to(root))))
                if s==11:
                    with np.load(path) as data:
                        fn=f'{arm}_{name}.webp';atlas(data['rgb'],camera/fn)
                        gallery[name]['instruction']=str(data['task_name']);gallery[name]['suite']=c['suite'];gallery[name]['earlier_studies']=exposure[c['suite'],c['task']]
                        gallery[name][arm]=dict(file=fn,goal=v['goal'],steps=v['actions'],frames=data['frames'].tolist(),cut=data['launch'].tolist())
    comparisons={};audit={}
    for name,(j,k) in COMPARISONS.items():
        left,right=LABELS[j],LABELS[k];primary=[];held=[];sens=[];qprefix=[];aw=[]
        for (s,case),first in groups[left].items():
            second=groups[right][s,case];task=first['task'];row=(task,s,first['goal'],second['goal']);primary.append(row)
            assert first['has_moveable_target']==second['has_moveable_target']
            if first['has_moveable_target']:held.append((task,s,first['held'],second['held']))
            with np.load(paths[left,s,case]) as a,np.load(paths[right,s,case]) as b:
                evidence=command_prefix(a,b);evidence.update(case=case,seed=s)
                if j==2 and k==1:
                    assert first['weight']==second['weight']
                    lot=compare(a,b)
                    evidence.update(first_different_launch=lot['first_different_launch'],commands_match_until_first_different_launch=lot['exact_commands'],q_match_until_first_different_launch=lot['first_premature_q'] is None,exterior_match_until_first_different_launch=lot['first_premature_camera'] is None)
                if evidence['same_start_components'][1:]==[True]*3:sens.append(row)
                if all(evidence['same_start_components']) and evidence['first_q_mismatch'] is None and evidence['first_exterior_mismatch'] is None and (k!=1 or (evidence['commands_match_until_first_different_launch'] and evidence['q_match_until_first_different_launch'] and evidence['exterior_match_until_first_different_launch'])):qprefix.append(row)
                aw.append(evidence)
        comparisons[name]=dict(native_goal=bootstrap(primary),target_lift_eligible=bootstrap(held),sensory_matched_native_goal=bootstrap(sens),exact_common_prefix_native_goal=bootstrap(qprefix),pairs=len(primary),exact_prefixes=len(qprefix))
        clean=lambda a:[v for v in a if v[0] in strict_tasks]
        comparisons[name]['strictly_fresh']=dict(native_goal=bootstrap(clean(primary)),target_lift_eligible=bootstrap(clean(held)),sensory_matched_native_goal=bootstrap(clean(sens)),exact_common_prefix_native_goal=bootstrap(clean(qprefix)),pairs=len(clean(primary)),exact_prefixes=len(clean(qprefix)))
        audit[name]=aw
    gross={}
    for arm,group in groups.items():
        gross[arm]={}
        for scope in ('all','familiar','withheld'):
            sg=[(seed,v) for (seed,case),v in group.items() if scope=='all' or (v['suite']=='10')==(scope=='withheld')]
            gross[arm][scope]=dict(n=len(sg),goal=sum(v['goal'] for s,v in sg),held=sum(v['held'] for s,v in sg),held_eligible=sum(v['has_moveable_target'] for s,v in sg),calls=sum(v['calls'] for s,v in sg),steps=sum(v['actions'] for s,v in sg),by_seed={str(s):[sum(v['goal'] for k,v in sg if k==s),sum(k==s for k,v in sg)] for s in spec['seeds']})
    def scoped(use_strict):
        subset=[v for v in flat if not use_strict or v['strictly_fresh']]
        tab={}
        for arm in LABELS:
            tab[arm]={}
            for label in ('all','familiar','withheld'):
                sg=[v for v in subset if v['arm']==arm and (label=='all' or (v['suite']=='10')==(label=='withheld'))]
                tab[arm][label]=dict(n=len(sg),goal=sum(v['goal'] for v in sg),held=sum(v['sustained_target_lift'] for v in sg),eligible=sum(v['eligible'] for v in sg),applied_commands=sum(v['steps'] for v in sg),planner_calls=sum(v['planner_calls'] for v in sg),mixer_windows=sum(v['mixer_windows'] for v in sg),by_seed={str(s):[sum(v['goal'] for v in sg if v['seed']==s),sum(v['seed']==s for v in sg)] for s in spec['seeds']})
        end={k:(v['strictly_fresh'] if use_strict else {name:item for name,item in v.items() if name!='strictly_fresh'}) for k,v in comparisons.items()}
        return dict(physical_initializations=len({v['case'] for v in subset}),native_episodes=len(subset),applied_commands=sum(v['steps'] for v in subset),planner_calls=sum(v['planner_calls'] for v in subset),outcomes=tab,contrasts=end)
    pops={'strictly_fresh_35':scoped(True),'all_40':scoped(False)}
    assert pops['strictly_fresh_35']['native_episodes']==315 and pops['all_40']['native_episodes']==360
    for population in ('all','familiar','withheld'):
        vals=[comparisons[n]['native_goal'][population] for n in COMPARISONS]
        assert vals[0]['a']-vals[0]['b']==(vals[1]['a']-vals[1]['b'])+(vals[2]['a']-vals[2]['b'])
    output=root/'native_trials.csv';tmp=output.with_suffix('.part')
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    tmp.replace(output);as_js(base/'reader/fresh_replays.js','freshReplays',gallery)
    write(root/'prefix_audit.json',audit);write(root/'published.json',dict(native_rows=len(flat),states=len(gallery),history_metadata_no_known_prior=sr['prior_zero_count'],registry=spec['roster'],populations=pops,prior_overlap=[r for r in sr['detail'] if r['fallback']],outcomes=gross,contrasts=comparisons,
         scope='Hash-selected official initial states within the original 40 instruction identities, zero checkpoint or threshold updates. After a pre-outcome exposure correction, 35 instruction–initialization pairs have no indexed previous use and five have a known or conservatively flagged prior record from one study apiece. Primary replication inference uses strictly_fresh_35; all_40 preserves every registered row. Selection occurred after the first cohort result and came before these native outcomes. Compare each task and fitting seed; uncertainty resamples whole tasks. Conditional prefix sensitivities retain no divergent command before the first applicable clock fork. Full prior registration and limits of the metadata exposure audit are in roster.json.'))
if __name__=='__main__':main(Path(sys.argv[1]))
