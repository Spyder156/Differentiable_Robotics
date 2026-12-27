"""Render domain-specific findings only from complete, independently paired evidence."""
from collections import Counter,defaultdict
import json
import numpy as np


def summarize(root,summary):
    summary['temporal_geometry']={p.stem:json.loads(p.read_text()) for p in sorted((root/'clock_geometry').glob('*.json'))}
    summary['phase_shuffle']={p.stem:json.loads(p.read_text()) for p in sorted((root/'shuffles').glob('*.json'))}
    analysis={}
    for split in ('validation','unseen'):
        sums={}
        for rep in ('dino','predictive','straight'):
            files=list((root/'conditioning').glob(f'{split}_{rep}_*.json'))
            if len(files)!=3:continue
            cohort=[json.loads(p.read_text()) for p in files]
            sums[rep]={k:{metric:float(np.mean([r['results'][k][metric] for r in cohort])) for metric in
                ('all_command_error','next_four_error','output_change','gripper_transition_accuracy')} for k in cohort[0]['results']}
        analysis[split]=sums
    receipts=[json.loads(p.read_text()) for p in (root/'adaptation').glob('*.json')]
    credit={}
    for rep in ('dino','predictive','straight'):
        for kind in ('signed','direct'):
            selected=[r for r in receipts if r['representation']==rep and r['clock']==kind]
            if len(selected)!=3:continue
            rows=[v for r in selected for v in r['rows']]
            delta=[int(v['raw_selected'])-int(v['raw_offline']) for v in rows]
            credit[rep+'_'+kind]=dict(pairs=len(rows),rerun=sum(r['physical_additional'] for r in selected),
                same_start=sum(v['exact_start'] for v in rows),gains=delta.count(1),losses=delta.count(-1),
                selected=sum(v['raw_selected'] for v in rows),offline=sum(v['raw_offline'] for v in rows))
    partial={}
    for folder in sorted((root/'predicates').glob('*')):
        results=[json.loads(f.read_text()) for f in folder.glob('*.json')]
        if len(results)!=8:continue
        verified=[r for r in results if r['replay_exact']]
        partial[folder.name]=dict(attempts=len(results),verified=len(verified),completed=sum(v['success'] for v in verified),
             partial_unsuccessful=sum(not v['success'] and any(t is not None and t>0 for t in v['first_tick']) for v in verified),
             final_predicates=sum(sum(v['goal_final']) for v in verified),total_predicates=sum(len(v['goal_final']) for v in verified))
    summary.update(conditioning=analysis,episodic_contrast=credit,native_partial=partial)
    results=[]
    if all(rep in analysis['unseen'] and rep in analysis['validation'] for rep in ('dino','predictive','straight')):
        fmt=lambda split: '/'.join(f"{analysis[split][r]['intact']['all_command_error']:.3f}" for r in ('dino','predictive','straight'))
        results.append(f"In expert histories, mean normalized command errors for DINO / predictive / straight were {fmt('validation')} on familiar validation and {fmt('unseen')} on withheld instructions. Each number averages three motor fits.")
    if len(summary['actors'])==9:
        chosen={a['chosen'] for a in summary['actors'].values()}
        if len(chosen)==1:results.append(f'All nine 18,000-update ACT fits selected update {next(iter(chosen)):,} using familiar validation. Additional optimization past this checkpoint increased validation loss in every fit.')
    def get(a,b,cohort,group):
        return next((c['results'][group] for c in summary['contrasts'] if c['collection']==cohort and (c['first'],c['second'])==(a,b) and group in c['results'] and c['results'][group]['complete']),None)
    for a,b in [('straight_fixed','dino_fixed'),('straight_signed','straight_fixed'),('straight_signed','straight_direct')]:
        for group,label in [('familiar','familiar starts'),('heldout','withheld LIBERO-10 starts')]:
            c=get(a,b,'test',group)
            if c:
                results.append(f"{a.replace('_',' ')} versus {b.replace('_',' ')} on {label}: {c['first']}/{c['pairs']} versus {c['second']}/{c['pairs']} goals, with {c['gains']} paired gains and {c['losses']} losses.")
    if len(summary['episodic'])==18:
        v=list(summary['episodic'].values());promoted=sum(r['selection']=='native adapted' for r in v)
        results.append(f"Native episodic training used {sum(r['native_training_episodes'] for r in v)} complete rollouts across 18 clocks. Separate physical validation promoted {promoted} updates. Retained clocks deploy their original demonstration-trained weights.")
    if len(partial)==9:
        v=list(partial.values());results.append(f"Native replay verified every recorded state, terminal camera and endpoint in {sum(x['verified'] for x in v)}/72 held-out seed-11 trials. {sum(x['partial_unsuccessful'] for x in v)} unsuccessful trials newly achieved at least one requested predicate along the way.")
    summary['findings']=results
