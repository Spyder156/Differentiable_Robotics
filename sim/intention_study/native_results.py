"""Matched inference on actual cases, treating repeated layouts and training seeds as clustered."""
from pathlib import Path
import json,time
from collections import Counter
import numpy as np
from native_roster import H
from native_mirror import save,sha


def read(path):return json.loads(path.read_text())

def bands(r):return ['all',r['suite'],'familiar-short' if r['suite']!='10' else 'unseen-long','reward-familiar' if r['reward_familiar'] else 'reward-held']

def contrast(tables,coeff,strict=False):
    # Each seed contributes the same fixed instruction and layout roster. Resample instructions and seeds independently.
    results={};rng=np.random.default_rng(20270101);labels=['all','familiar-short','unseen-long','reward-familiar','reward-held','spatial','object','goal','10']
    for label in labels:
        sel=[]
        for tab in tables:
            ids=set.intersection(*(set(x) for x in tab));rs=[]
            for cid in sorted(ids):
                rows=[t[cid] for t in tab];first=rows[0]
                if label not in bands(first):continue
                if strict and not all(r.get('strict_prefix',False) and r.get('reached',False) for r in rows):continue
                rs.append(((first['suite'],first['task']),[int(r['goal']) for r in rows],int(all(r['initial']==first['initial'] for r in rows))))
            sel.append(rs)
        tasks=sorted(set(t for rs in sel for t,_,_ in rs));seeds=len(tables)
        if not tasks:continue
        u=np.zeros((seeds,len(tasks)));n=np.zeros_like(u);totals=np.zeros(len(coeff),int);deltas=[];matched=0
        for i,rs in enumerate(sel):
            for t,values,reset in rs:
                j=tasks.index(t);d=float(np.dot(values,coeff));u[i,j]+=d;n[i,j]+=1;totals+=values;deltas.append(d);matched+=reset
        ns=10000;sr=rng.integers(seeds,size=(ns,seeds));tr=rng.integers(len(tasks),size=(ns,len(tasks)));drawu=u[sr[:,:,None],tr[:,None,:]].sum((1,2));drawn=n[sr[:,:,None],tr[:,None,:]].sum((1,2));ci=np.quantile(drawu[drawn>0]/drawn[drawn>0],[.025,.975]);deltas=np.asarray(deltas)
        results[label]=dict(paired=len(deltas),instructions=len(tasks),training_seeds=seeds,arm_goals=totals.tolist(),positive=int((deltas>0).sum()),negative=int((deltas<0).sum()),risk_difference=float(deltas.mean()),percentile_95=ci.tolist(),exact_initial_fingerprints=matched)
    return results


def acquisition_strata(tables,pairs):
    """Condition descriptively on the two physically realized lifting outcomes."""
    if not all(k in tables for pair in pairs for k in pair):
        return None
    strata={}
    for left,right in pairs:
        for cid,l in tables[left].items():
            r=tables[right][cid]
            assert l['has_named_target']==r['has_named_target']
            eligible=l['has_named_target']
            key=('lift' if l['named_target_lift'] else 'no-lift')+'/'+('lift' if r['named_target_lift'] else 'no-lift') if eligible else 'ineligible'
            row=strata.setdefault(key,dict(cases=0,removed_goals=0,ordinary_goals=0,removed_wins=0,removed_losses=0))
            row['cases']+=1;row['removed_goals']+=int(l['goal']);row['ordinary_goals']+=int(r['goal'])
            row['removed_wins']+=int(l['goal'] and not r['goal']);row['removed_losses']+=int(r['goal'] and not l['goal'])
    return dict(strata=strata,description='Post hoc matched grouping based on both policies’ realized named-object bilateral grasp and 25 mm lift. These outcome-conditioned groups describe where official goals differ; they do not identify the isolated causal effect of a post-lift stage.')


def summaries(n):
    tables={};outputs={};by_seed={};keys=['goal','queries','steps','named_target_lift','named_regained_after_lift']
    for path in (n/'scores').glob('*.json'):
        name=path.stem;table={p.stem:read(p) for p in (n/'audit'/name).glob('*.json')};assert len(table)==(16 if name.startswith('prior_') else 32 if name.startswith('confirm_') else 80);tables[name]=table
    def add(name,sets,coeff,strict=False):
        if all(k in tables for group in sets for k in group):outputs[name]=dict(arms_by_seed=sets,coefficients=coeff,strict_reached=strict,groups=contrast([[tables[k] for k in group] for group in sets],coeff,strict))
    for steps,seeds in ((300,[11]),(1800,[11]),(5400,[11,22,33])):
        for name,left,right in [('intent_minus_command_fixed','intention_{}_{}_fixed','command_{}_{}_fixed'),('intent_minus_command_geo','intention_{}_{}_geometry','command_{}_{}_geometry'),('geo_minus_fixed_intent','intention_{}_{}_geometry','intention_{}_{}_fixed'),('geo_minus_fixed_command','command_{}_{}_geometry','command_{}_{}_fixed')]:
            for s in seeds:add(f'{steps}_{name}_seed{s}',[[left.format(s,steps),right.format(s,steps)]],[1,-1])
            if len(seeds)>1:add(f'{steps}_{name}_pooled',[[left.format(s,steps),right.format(s,steps)] for s in seeds],[1,-1])
        add(f'{steps}_timing_by_executor_interaction',[[f'intention_{s}_{steps}_geometry',f'intention_{s}_{steps}_fixed',f'command_{s}_{steps}_geometry',f'command_{s}_{steps}_fixed'] for s in seeds],[1,-1,-1,1])
    for t in (15,75):
        for src in ('previous','zero'):
            for strict in (False,True):add(f'swap_{src}_vs_sham_t{t}_'+('strict' if strict else 'all'),[[f'swap_{src}_t{t}',f'swap_sham_t{t}']],[1,-1],strict)
        add(f'sham_t{t}_vs_ordinary',[[f'swap_sham_t{t}','intention_11_5400_fixed']],[1,-1])
    for method in ('command','intention'):
        add(f'{method}_vs_warm',[[f'{method}_11_5400_fixed','warm_fixed_11_9600']],[1,-1])
        add(f'direct_{method}_geo_minus_fixed',[[f'direct_{method}_11_selected_geometry',f'direct_{method}_11_selected_fixed']],[1,-1])
        add(f'direct_{method}_fixed_minus_warm',[[f'direct_{method}_11_selected_fixed','warm_fixed_11_9600']],[1,-1])
    for schedule in ('fixed','geometry'):
        add('direct_intent_minus_command_'+schedule,[[f'direct_intention_11_selected_{schedule}',f'direct_command_11_selected_{schedule}']],[1,-1])
    for seed in (11,22,33):
        add(f'chunk_minus_frame_{seed}',[[f'weight_chunk_{seed}_5400_pinned',f'weight_frame_{seed}_5400_pinned']],[1,-1]);add(f'pg_minus_bc_{seed}',[[f'return_pg_{seed}',f'return_bc_{seed}']],[1,-1])
    add('chunk_minus_frame_pooled',[[f'weight_chunk_{s}_5400_pinned',f'weight_frame_{s}_5400_pinned'] for s in (11,22,33)],[1,-1]);add('pg_minus_bc_pooled',[[f'return_pg_{s}',f'return_bc_{s}'] for s in (11,22,33)],[1,-1]);
    for method in ('pg','bc'):add(f'{method}_minus_frozen_prior_pooled',[[f'return_{method}_{s}','return_prior'] for s in (11,22,33)],[1,-1])
    prior_pairs=[[f'prior_removed_{seed}_1800',f'prior_normal_{seed}_1800'] for seed in (11,22,33)]
    for seed,pair in zip((11,22,33),prior_pairs):add(f'removed_minus_normal_{seed}',[pair],[1,-1])
    add('removed_minus_normal_pooled',prior_pairs,[1,-1])
    confirm_pairs=[[f'confirm_removed_{s}_1800',f'confirm_normal_{s}_1800'] for s in (11,22,33)]
    for seed,pair in zip((11,22,33),confirm_pairs):add(f'confirm_removed_minus_normal_{seed}',[pair],[1,-1])
    add('confirm_removed_minus_normal_pooled',confirm_pairs,[1,-1])
    for tag,table in tables.items():
        if tag.startswith('swap_'):
            strict=[r for r in table.values() if r.get('strict_prefix') and r.get('reached')];by_seed[tag]=dict(all=len(table),executed=sum(r['override'] for r in table.values()),exact=len(strict),named_target_at_fork=sum(r['named_at_fork'] for r in strict),named_target_lifted_at_fork=sum(r['named_lift_at_fork'] for r in strict),named_target_touched_by_grasp_before_fork=sum(r['named_pre_fork'] for r in strict),new_named_acquisitions_during_five=sum(r['named_during_five'] and not r['named_at_fork'] for r in strict),baseline_new_named_acquisitions_during_five=sum(r['baseline_named_during_five'] and not r['named_at_fork'] for r in strict),changed_first_arm=sum(r['first_arm_delta']>1e-5 for r in strict),median_token_displacement=float(np.median([r['code_shift_norm'] for r in strict])) if strict else None,first_jaw_differences=sum(r['first_jaw_delta'] for r in strict),first_arm_delta_median=float(np.median([r['first_arm_delta'] for r in strict])) if strict else None,mm_at_next_query_median=float(np.median([r['end_commit_ee_mm'] for r in strict])) if strict else None,prefix_difference_counts=dict(Counter(k for r in table.values() for k,v in r['prefix'].items() if not v)))
    out=n/'comparisons.json';save(out,dict(completed_80case_arms=sum(len(t)==80 for t in tables.values()),completed_all_arms=len(tables),contrasts=outputs,swap_mechanism=by_seed,confirmation_acquisition=acquisition_strata(tables,confirm_pairs),uncertainty='10,000 paired bootstrap replicates. Resample whole instructions with all physical layouts, plus whole training seeds for pooled contrasts. Registered held subset has 22 instructions; 10 long tasks were absent from motor fitting.'))
    return len(tables)

if __name__=='__main__':
    n=H/'native';last=-1
    while True:
        files=len(list((n/'scores').glob('*.json')))
        if files!=last:summaries(n);last=files
        if (n/'same_case_summaries.json').exists():summaries(n);break
        time.sleep(20)
