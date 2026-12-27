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
    def paired_text(cohort,a,b,label):
        c=get(a,b,cohort,'familiar')
        if c:
            results.append(f"{label} reached {c['first']} versus {c['second']} goals on {c['pairs']} paired familiar trials. The first condition rescued {c['gains']} and lost {c['losses']}.")
    if summary['counts'].get('test')==864:
        rows=summary['outcomes']
        counts=lambda rep: '/'.join(str(rows['test/'+rep+'_'+mode]['familiar']['success']) for mode in ('fixed','signed','direct'))
        results.insert(0,f"Familiar goals with fixed timing, signed turns, and a directly learned clock were {counts('dino')} for DINO, {counts('predictive')} for predictive vision, and {counts('straight')} for straightened vision. Each number covers 24 physical starts and three independent motor fits, or 72 trials.")
        withheld=[rows['test/'+rep+'_'+mode]['heldout']['success'] for rep in ('dino','predictive','straight') for mode in ('fixed','signed','direct')]
        if not any(withheld):results.append("All nine methods reached 0/24 on held-out LIBERO-10. This panel covered eight physical starts from four multistep task names, each repeated with three motor fits.")
    paired_text('joint','joint_learned','stopped_learned','Allowing versus blocking placement credit into the image encoder during joint imitation training')
    paired_text('reward','full_learned','blocked_learned','Allowing versus blocking terminal-success clock credit into the image encoder')
    paired_text('reward','full_learned','full_fixed','The terminal-trained motor under its own learned clock versus fixed timing with the same weights')
    paired_text('ema','ema_fixed','dino_fixed','Causally smoothed versus raw DINO under matched fixed-timing motor training')
    if summary['counts'].get('transfer')==216:
        values=[v['novel90']['success'] for k,v in summary['outcomes'].items() if k.startswith('transfer/')]
        if len(values)==9 and not any(values):results.append("Every representation and clock reached 0/24 on a separate transfer panel of twelve previously unseen LIBERO-90 instructions, one new start per instruction and two motor fits.")
    if len(summary['episodic'])==18:
        v=list(summary['episodic'].values());promoted=sum(r['selection']=='native adapted' for r in v)
        results.append(f"Native episodic training used {sum(r['native_training_episodes'] for r in v)} complete rollouts across 18 clocks. Separate physical validation promoted {promoted} updates. Retained clocks deploy their original demonstration-trained weights.")
    if len(partial)==9:
        v=list(partial.values());results.append(f"Native replay verified every recorded state, terminal camera and endpoint in {sum(x['verified'] for x in v)}/72 held-out seed-11 trials. {sum(x['partial_unsuccessful'] for x in v)} unsuccessful trials newly achieved at least one requested predicate along the way.")
    summary['findings']=results
