"""Compare complete paired physics rows, clustering the three model fits and starts within tasks."""
from pathlib import Path
import collections,csv,json,sys
import numpy as np
from audit_time import write

R=Path('/workspace/physical_time')
CONTRASTS={
    'trained_turn_vs_fixed':(('physical_turn','dynamic'),('physical_fixed','fixed')),
    'geometrically_trained_motor_vs_fixed_motor_both_fixed6':(('physical_turn','fixed'),('physical_fixed','fixed')),
    'trained_turn_vs_direct':(('physical_turn','dynamic'),('physical_direct','dynamic')),
    'turn_vs_own_drawn_duration':(('physical_turn','dynamic'),('physical_turn','duration_draw')),
    'turn_vs_own_fixed6':(('physical_turn','dynamic'),('physical_turn','fixed')),
    'emitted_vs_revised_training':(('emitted_turn','dynamic'),('physical_turn','dynamic')),
    'emitted_vs_own_duration':(('emitted_turn','dynamic'),('emitted_turn','duration_draw')),
    'same_revised_motor_switch_to_emitted':(('physical_turn','emitted_clock'),('physical_turn','dynamic')),
    'same_emitted_motor_switch_to_revised':(('emitted_turn','revised_clock'),('emitted_turn','dynamic')),
    'remove_ordinal_only':(('elapsed_turn','dynamic'),('ordinal_seconds_turn','dynamic')),
    'full_physical_vs_elapsed_only':(('physical_turn','dynamic'),('elapsed_turn','dynamic')),
    'full_physical_vs_historical_turn':(('physical_turn','dynamic'),('legacy_turn','turn')),
    'full_physical_fixed_vs_original_fixed':(('physical_fixed','fixed'),('legacy_fixed','fixed')),
    'full_physical_direct_vs_original_direct':(('physical_direct','dynamic'),('legacy_direct','direct')),
    'old_turn_vs_own_duration':(('legacy_turn','turn'),('legacy_turn','duration_draw')),
    'rate_change_at_original_ordinal_actor_training':(('ordinal_seconds_turn','dynamic'),('legacy_turn','turn')),
}
def paired(rows):
    if not rows:return None
    a=np.array([x[2] for x in rows],float);b=np.array([x[3] for x in rows],float);d=a-b
    t=np.array([x[0] for x in rows]);names=np.unique(t);sums=np.array([d[t==v].sum() for v in names]);ns=np.array([(t==v).sum() for v in names]);ix=np.random.default_rng(19).integers(len(names),size=(10000,len(names)))
    results=dict(n=len(rows),tasks=len(names),a=int(a.sum()),b=int(b.sum()),wins=int((d>0).sum()),losses=int((d<0).sum()),delta_points=float(100*d.mean()),
                task_cluster_ci95_points=(100*np.quantile(sums[ix].sum(1)/ns[ix].sum(1),[.025,.975])).tolist(),per_seed={},by_task={})
    for seed in (11,22,33):
        mask=np.array([v[1]==seed for v in rows]);results['per_seed'][str(seed)]=[int(a[mask].sum()),int(b[mask].sum()),int(mask.sum())]
    for k in names:results['by_task'][k]=[int(a[t==k].sum()),int(b[t==k].sum()),int((t==k).sum())]
    return results

def read(path):
    with np.load(path) as f:
        cut=f['launch'];n=int(f['steps']);act=f['a'];plans=f['proposal']
        assert len(act)==n and len(cut)==len(plans) and len(cut)>0 and cut[0]==0
        assert all(((cut>=t)&(cut<t+12)).sum()==2 for t in range(0,n-11,12))
        ix=np.searchsorted(cut,np.arange(n),side='right')-1;assert np.array_equal(act,plans[ix,np.arange(n)-cut[ix]])
        target=f['terminals'].astype(int);gr=f['grasp'];rise=f['rise']
        checks=f['valid_bend'] if 'valid_bend' in f.files else np.ones(len(f['boundary_ticks']),bool)
        candidates=f['boundary_ticks'];actor_name=str(f['actor'])
        # Count attention windows processed, including historical endpoint triplets and independent clock-only passes.
        mult=2 if 'clock_only' in path.parts else 3 if actor_name.startswith('emitted_turn_') else 1
        extra=3 if actor_name.endswith('_emitted_clock') else 1 if actor_name.endswith('_revised_clock') else 0
        mixed=((n+11)//12+len(candidates))*mult+extra*len(candidates)
        actual_score=f['turn'];hazard=f['hazard'] if 'hazard' in f.files else f['boundary_hazard']
        held=(gr[:,target]&(rise[:,target]>=.025)) if len(target) else np.zeros((n+1,0),bool)
        sustained=(held[:-2]&held[1:-1]&held[2:]).any()
        d=np.diff(np.r_[cut,n]);second=(cut%12)[(cut%12)!=0]
        return dict(goal=bool(f['success']),held=bool(sustained),has_moveable_target=bool(len(target)),actions=n,calls=len(cut),last_partial=n%12,
                    start=f['start'].tolist(),weight=str(f['checkpoint']),mean_horizon=float(d.mean()),splits=collections.Counter(map(int,second)),
                    mixer_windows=mixed,eligible_clock_queries=len(candidates),geometry_guard_suppressed=int((~checks).sum()),mean_bend=float(np.mean(actual_score)) if len(actual_score) else None,
                    mean_hazard=float(np.mean(hazard)) if len(hazard) else None,case=path.stem,task=f"{str(f['suite'])}/{int(f['task']):02d}",init=int(f['init']),suite=str(f['suite']))

def main(root,complete=False):
    spec=json.loads((root/'protocol.json').read_text());seeds=spec['seeds'];canon=lambda c:f"{c['suite']}_t{c['task']:02}_i{c['init']:02}"
    ids=[canon(c) for c in spec['cases']];store={};counts={};shared={};checks=0;component_counts=np.zeros(4,dtype=int);discrepancies=[]
    configs=sorted(set(entry for pair in CONTRASTS.values() for entry in pair))
    for mode,rule in configs:
        for seed in seeds:
            tag=f'{mode}_{seed}_{rule}';folder=root/'native'/tag
            paths=sorted(folder.glob('*.npz'));counts[tag]=len(paths)
            if len(paths)!=80:
                if complete:raise ValueError((tag,len(paths)))
                continue
            group={p.stem:read(p) for p in paths};assert set(group)==set(ids)
            for uid,v in group.items():
                if uid in shared:
                    same=np.array(v['start'])==shared[uid];assert len(same)==4
                    component_counts+=same
                    if not same.all():discrepancies.append(dict(case=uid,arm=tag,same=same.tolist()))
                    checks+=1
                else:shared[uid]=v['start']
            store[tag]=group
    endpoints={};rates={}
    for (m,r) in configs:
        models=[f'{m}_{seed}_{r}' for seed in seeds]
        if not all(k in store for k in models):continue
        tag=m+'/'+r
        rates[tag]={}
        for split in ('all','familiar','withheld'):
            group=[v for k in models for v in store[k].values() if split=='all' or (v['suite']=='10')==(split=='withheld')]
            choices=collections.Counter()
            for g in group:choices.update(g['splits'])
            rates[tag][split]=dict(n=len(group),success=sum(x['goal'] for x in group),held=sum(x['held'] for x in group),held_eligible_n=sum(x['has_moveable_target'] for x in group),native_controls=sum(x['actions'] for x in group),
                                   planner_calls=sum(x['calls'] for x in group),mixer_windows=sum(x['mixer_windows'] for x in group),eligible_clock_queries=sum(x['eligible_clock_queries'] for x in group),geometry_guard_suppressed=sum(x['geometry_guard_suppressed'] for x in group),calls_per_100_controls=100*sum(x['calls'] for x in group)/sum(x['actions'] for x in group),
                                   native_second_launch_phase_counts=dict(choices),nonempty_partial_blocks=sum(x['last_partial']>0 for x in group),
                                   by_seed={str(s):[sum(x['goal'] for x in store[k].values() if split=='all' or (x['suite']=='10')==(split=='withheld')),sum(split=='all' or (x['suite']=='10')==(split=='withheld') for x in store[k].values())] for s,k in zip(seeds,models)})
    for name,((m1,d1),(m2,d2)) in CONTRASTS.items():
        left=[f'{m1}_{s}_{d1}' for s in seeds];right=[f'{m2}_{s}_{d2}' for s in seeds]
        if not all(k in store for k in left+right):continue
        endpoints[name]={}
        for pop in ('all','familiar','withheld'):
            endpoints[name][pop]={}
            for outcome in ('goal','held'):
                rows=[]
                for seed,l,r in zip(seeds,left,right):
                    for uid in ids:
                        u,v=store[l][uid],store[r][uid]
                        if pop=='all' or (u['suite']=='10')==(pop=='withheld'):rows.append((u['task'],seed,u[outcome],v[outcome]))
                endpoints[name][pop][outcome]=paired(rows)
                if outcome=='held':
                    eligible=[]
                    for seed,l,r in zip(seeds,left,right):
                        for uid in ids:
                            a,b=store[l][uid],store[r][uid]
                            if pop!='all' and (a['suite']=='10')!=(pop=='withheld'):continue
                            assert a['has_moveable_target']==b['has_moveable_target']
                            if a['has_moveable_target']:eligible.append((a['task'],seed,a['held'],b['held']))
                    endpoints[name][pop]['held_on_target_eligible_starts']=paired(eligible)
                if outcome=='goal':
                    sensory=[];full=[]
                    for seed,l,r in zip(seeds,left,right):
                        for uid in ids:
                            a,b=store[l][uid],store[r][uid]
                            if pop!='all' and (a['suite']=='10')!=(pop=='withheld'):continue
                            row=(a['task'],seed,a['goal'],b['goal'])
                            if a['start'][1:]==b['start'][1:]:sensory.append(row)
                            if a['start']==b['start']:full.append(row)
                    endpoints[name][pop]['identical_sensory_start_goal']=paired(sensory) if len(sensory)!=len(rows) else {'same_as':'goal','n':len(rows)}
                    endpoints[name][pop]['identical_full_start_goal']=paired(full) if len(full)!=len(rows) else {'same_as':'goal','n':len(rows)}
    decomposition={}
    for population in ('all','familiar','withheld'):
        needed=['trained_turn_vs_fixed','turn_vs_own_fixed6','geometrically_trained_motor_vs_fixed_motor_both_fixed6']
        if not all(k in endpoints for k in needed):continue
        for outcome in ['goal','held']:
            total,clock,motor=[endpoints[k][population][outcome] for k in needed]
            assert total['n']==clock['n']==motor['n'] and total['a']-total['b']==clock['a']-clock['b']+motor['a']-motor['b']
            decomposition[population+'/'+outcome]=dict(total_success_count_difference=total['a']-total['b'],same_turn_motor_adaptive_minus_fixed_clock=clock['a']-clock['b'],both_fixed_clock_turn_trained_minus_fixed_trained_motor=motor['a']-motor['b'],n=total['n'],method='Exact additive comparison along the preregistered common fixed-six schedule. Each physical condition is separately executed and whole-task paired intervals are reported for each constituent contrast. These are conditional contrasts, not a causal mediation effect.')
    history={};old_ref=root/'legacy_tapes/native/fixed_11_fixed'
    if 'legacy_fixed_11_fixed' in store:
        for uid,v in store['legacy_fixed_11_fixed'].items():
            with np.load(old_ref/(uid+'.npz')) as f,np.load(root/'native/legacy_fixed_11_fixed'/(uid+'.npz')) as g:
                k=min(len(f['a']),len(g['a']));e=np.max(np.abs(f['a'][:k]-g['a'][:k]),axis=1);where=np.flatnonzero(e>1e-6)
                history[uid]=dict(old_goal=bool(f['success']),new_goal=v['goal'],same_reset=np.array_equal(f['start'],g['start']),old_steps=len(f['a']),new_steps=len(g['a']),
                                 first_action_delta_at=int(where[0]) if len(where) else None,first_command_max=float(e[0]),same_exterior=np.array_equal(f['start'][1],g['start'][1]),same_wrist=np.array_equal(f['start'][2],g['start'][2]),same_q=np.array_equal(f['start'][3],g['start'][3]),same_full_actions=np.array_equal(f['a'],g['a']))
    out=dict(case_count=len(ids),seeds=seeds,counts=counts,all_rows=sum(counts.values()),conditions=len(configs)*len(seeds),paired_reset_checks=checks,
             reset_hash_order=['native_snapshot','exterior','wrist','measured_q'],component_matches=component_counts.tolist(),reset_disagreements=discrepancies,outcomes=rates,paired=endpoints,fixed_schedule_decomposition=decomposition,old_device_reference=history,calculation='Physical success occurs at native task goal. Held requires native named bilateral grasp + 25mm rise for three successive real ticks in any instructed moveable target. All timings enforce two launches per completed 12-step block; actual calls include terminal partial blocks. Three fit seeds and both scene starts remain together within 40 task-cluster bootstrap units. Withheld = ten LIBERO-10 instruction names absent from imitation fitting.')
    if complete:
        path=root/'native_trials.csv';temp=path.with_suffix('.part')
        fields=['mode','seed','rule','suite','task','init','goal','held','has_moveable_target','actions','calls','mixer_windows','eligible_clock_queries','geometry_guard_suppressed','mean_bend','mean_hazard','fingerprint','exterior_sha256','wrist_sha256','q_sha256','raw_trace']
        with temp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for mode,rule in configs:
                for seed in seeds:
                    label=f'{mode}_{seed}_{rule}'
                    for uid in ids:
                        v=store[label][uid]
                        writer.writerow(dict(mode=mode,seed=seed,rule=rule,**{k:v[k] for k in ('suite','task','init','goal','held','has_moveable_target','actions','calls','mixer_windows','eligible_clock_queries','geometry_guard_suppressed','mean_bend','mean_hazard')},**dict(zip(('fingerprint','exterior_sha256','wrist_sha256','q_sha256'),v['start'])),raw_trace=f'native/{label}/{uid}.npz'))
        temp.replace(path)
    write(root/('native_summary.json' if complete else 'native_interim.json'),out)
    print(len(store),len(counts),sum(counts.values()),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),'--complete' in sys.argv)
