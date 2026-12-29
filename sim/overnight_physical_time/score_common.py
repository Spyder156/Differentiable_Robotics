"""Pair the source-hazard intervention to the original adaptive motor and independent draw."""
import collections,csv,json,sys
from pathlib import Path
import numpy as np
from audit_time import stat,write
from score_time import paired

def first_true(x):return int(np.flatnonzero(x)[0]) if np.any(x) else None
def compare(a,b):
    na,nb=len(a['a']),len(b['a']);n=min(na,nb);aa=np.isin(np.arange(n),a['launch']);bb=np.isin(np.arange(n),b['launch'])
    fork=first_true(aa!=bb);m=n if fork is None else fork
    action=np.max(abs(a['a'][:m]-b['a'][:m]),axis=1) if m else np.zeros(0)
    qlimit=min(n,m+1);qs=np.max(abs(a['q'][:qlimit]-b['q'][:qlimit]),axis=1)
    images=a['img'][:qlimit]!=b['img'][:qlimit]
    control={int(t):float(u) for t,u in zip(b['boundary_ticks'],b['uniform_draw'])}
    shared=[(float(u),control[int(t)]) for t,u in zip(a['boundary_ticks'],a['uniform_draw']) if int(t) in control]
    assert all(i==j for i,j in shared)
    return dict(first_different_launch=fork,common_actions=m,common_length=n,exact_commands=np.array_equal(a['a'][:m],b['a'][:m]),
                max_common_command_error=float(np.max(action,initial=0)),first_premature_command=first_true(action>0),
                max_common_q_error=float(np.max(qs,initial=0)),first_premature_q=first_true(qs>0),first_premature_camera=first_true(images),
                times_with_identical_uniform=len(shared),same_full_timing=fork is None and na==nb,complete_command_equal=np.array_equal(a['a'],b['a']),
                native_steps=[na,nb],start_components=np.equal(a['start'],b['start']).tolist(),goals=[int(a['success']),int(b['success'])])

def main(base):
    root=base/'common_hazards';spec=json.loads((root/'protocol.json').read_text());all_results={};csv_rows=[]
    for mode in spec['modes']:
        observations=[];checks=[];independent=[];observed_delta=[];flips=0;opportunities=0
        for seed in spec['seeds']:
            slug=f'{mode}_{seed}';folder=root/'native'/(slug+'_common_hazard');assert len(list(folder.glob('*.npz')))==80
            for case in spec['cases']:
                suite,t,i=case['suite'],case['task'],case['init'];k=f'{suite}_t{t:02d}_i{i:02d}';name=k+'.npz'
                with np.load(folder/name) as control,np.load(base/'native'/(slug+'_dynamic')/name) as original,np.load(base/'native'/(slug+'_duration_draw')/name) as legacy:
                    chk=compare(original,control);chk.update(case=k,seed=seed,suite=suite);checks.append(chk)
                    first,second=chk['goals'];observations.append((suite+'/'+str(t),seed,first,second));independent.append((suite+'/'+str(t),seed,int(legacy['success']),second))
                    prob=control['retained_hypothetical_learned_hazard'];const=control['hazard'];u=control['uniform_draw'];mask=np.asarray(control['boundary_ticks'])%12!=10
                    flips+=int(np.sum(((u<prob)!=(u<const))[mask]));opportunities+=int(mask.sum());observed_delta.extend(np.abs((prob-const)[mask]).tolist())
                    csv_rows.append((mode,seed,suite,t,i,first,second,int(legacy['success']),int(original['steps']),int(control['steps']),len(original['launch']),len(control['launch']),chk['first_different_launch'],chk['exact_commands'],chk['first_premature_q'],chk['first_premature_camera']))
        def select(rows,key):return [v for v in rows if key=='all' or v[0].startswith('10/')==(key=='withheld')]
        def summary(rows):return {key:paired(select(rows,key)) for key in ('all','familiar','withheld')}
        ex=[v for v in checks if all(v['start_components']) and v['exact_commands'] and v['first_premature_q'] is None and v['first_premature_camera'] is None]
        matched=[(v['suite']+'/'+v['case'].split('_t')[1][:2],v['seed'],*v['goals']) for v in ex]
        forks=[v['first_different_launch'] for v in checks if v['first_different_launch'] is not None]
        all_results[mode]=dict(adaptive_vs_common=summary(observations),independent_draw_vs_common=summary(independent),exact_common_prefix_sensitivity=summary(matched),
            exact_common_native_pair_count=len(ex),equal_schedule_at_every_step=sum(v['same_full_timing'] for v in checks),schedule_divergence_in_common_lifetime=len(forks),first_divergence_tick=stat(forks) if forks else None,
            native_identical_controls_entire_episode=sum(v['complete_command_equal'] for v in checks),start_component_count=np.sum([v['start_components'] for v in checks],axis=0).tolist(),
            phase_hazard_absolute_difference_on_control_histories=stat(observed_delta),candidate_action_switches_at_identical_uniform=flips,nonforced_candidate_checks=opportunities,
            audit=checks)
    p=root/'matched_trials.csv';temp=p.with_suffix('.part')
    with temp.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['motor','seed','suite','task','init','adaptive_goal','common_hazard_goal','independent_duration_goal','adaptive_steps','control_steps','adaptive_calls','control_calls','first_different_launch','exact_prefork_commands','first_prefork_q_discrepancy','first_prefork_image_discrepancy']);writer.writerows(csv_rows)
    temp.replace(p)
    write(root/'published.json',dict(protocol='Source-only duration probability at each candidate conditioned on surviving earlier candidates. Uses the same uniform as the trained adaptive gate, task, scene, seed and motor. Independent-duration comparator uses a single separate block uniform. Every native control restores real simulator feedback. Counts retain all starts. Command equality includes controls strictly before the first different launch. Observation equality includes the input at that launch. Support subsets are explicit and each complete task is a statistical cluster.',native_rows=len(csv_rows),new_applied_commands=sum(int(v[9]) for v in csv_rows),new_planner_calls=sum(int(v[11]) for v in csv_rows),modes=all_results))
if __name__=='__main__':main(Path(sys.argv[1]))
