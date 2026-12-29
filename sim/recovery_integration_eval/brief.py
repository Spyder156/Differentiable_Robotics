"""Publish a concise, auditable numerical summary of completed registered comparisons."""
import argparse
from pathlib import Path
from common import read


def describe(row):
    lo,hi=row['cluster_ci_points']
    return f"{row['a']}/{row['n']} vs {row['b']}/{row['n']}; {row['rescued']} wins, {row['spoiled']} losses; {row['points']:+.1f} pp [{lo:+.1f}, {hi:+.1f}]"


def build(root):
    a=root/'analysis';v=read(a/'native_test.json');source=read(a/'source_support.json')
    lines=['# Recovery, timing and task success','',
           'Nine instructions, two independent layouts and five physical conditions contributed 90 matched starts. All five actuators were physically exercised from the same initial settings. Sealed gate decisions select among those futures. Positive changes mean more completed LIBERO goals. Brackets give 95% intervals from resampling whole instructions.','',
           '## What the same frozen ACT can accomplish','',
           '| Intervention | Goals vs carry | Paired rescues / spoils | Held target lifts | ACT queries / 100 controls |',
           '|---|---:|---:|---:|---:|']
    group=v['groups']['all']
    for arm,name in [('carry','Carry'),('early_refresh','Fresh ACT query early'),('late_refresh','Fresh ACT query late'),('early_retry','Reference retry early'),('late_retry','Reference retry late')]:
        y=group[arm+' vs carry'];lines.append(f"| {name} | {y['a']} / {y['b']} | {y['rescued']} / {y['spoiled']} | {y['held_lift']} | {100*y['actual_act_calls']/y['applied_controls']:.2f} |")
    lines+=['','The reference controller has an annotated task example, calibrated visual matching and a measured-pose servo. The fresh ACT query updates its own queued commands. The trial provides the early/late opportunities to both.','',
             '## Does geometry choose better than an equally equipped direct gate?','']
    for fam,title in [('act_query','ACT requery'),('reference_retry','Reference-assisted retry')]:
        g=v['gate_contrasts'][fam]['all']['ensemble'];src=source['timing'][fam]
        lines+=['- **'+title+'**. '+describe(g['signed_vs']['direct']).replace(';',',')+'. The signed and direct clocks chose different actions on '+str(g['action_disagreements_signed_direct'])+' of 90 starts. '+str(src['count'])+' of 60 source starts supplied a genuine return preference.']
    if (a/'proprio/scores.json').exists():
        p=read(a/'proprio/scores.json')['result'];lines+=['','## Do measured fingers and wrist motion suffice?','']
        for fam,title in [('act_query','ACT requery'),('reference_retry','Reference-assisted retry')]:
            r=p[fam]['all'];lines+=['- **'+title+'**. Finger-feedback vs signed geometry achieved '+describe(r['paired']['signed']).replace(';',',')+'. The finger-feedback rule issued '+str(r['elective'])+' interventions.']
    if (a/'live_native.json').exists():
        live=read(a/'live_native.json')
        if live['motor_vs_ordinary']:
            lines+=['','## What changed after training the motor?','',
                    'Both copies start from the same pretrained ACT. They receive identical ordinary demonstrations, recovery observations and update counts. On recovery observations, one learns the original ACT’s actions and the other learns commands from successful source recoveries. Both make up their own commands at evaluation.','']
            for seed,x in live['motor_vs_ordinary'].items():
                r=x['all'];lines.append(f"- **Adaptation seed {seed}**. Recovery-trained vs ordinary at the same ten-tick cadence reached "+describe(r).replace(';',',')+f". Named-target lifts were {r['lift_a']} vs {r['lift_b']}.")
            combined=live['paired_across_seeds']
            if 'taught' in combined and len(live['motor_vs_ordinary'])>1:
                lines+=['','The same physical starts are repeated for every adaptation seed. The interval resamples entire instructions while keeping each start and all of its seeds together.','',
                        '| Source recovery teaching | Unique starts | Seed-matched trials | Corrected goals | Ordinary goals | Paired change, pp [95%] |','|---|---:|---:|---:|---:|---:|']
                for key,label in [('all','All instructions'),('taught','Successful examples available'),('enrolled_without_positive','Enrolled with zero successes'),('withheld','Absent from recovery training')]:
                    r=combined[key];lo,hi=r['cluster_ci_points']
                    lines.append(f"| {label} | {r['unique_physical_starts']} | {r['n']} | {r['a']} | {r['b']} | {r['points']:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
                lines+=['','The groups contain different instructions. Their score differences combine teaching coverage and task difficulty.']
    if (a/'stale_control.json').exists():
        d=read(a/'stale_control.json');lines+=['','## How much does refreshing the sensory history matter?','',
            'The stale branch queries the original ACT on its previous history and starts its previous plan over. Both alternatives make the same extra query at the same opportunity.','']
        for phase,p in d['panels'].items():
            lines.append('- **'+phase.title()+'**. Fresh history vs stale history reached '+describe(p['groups']['all']['fresh vs stale']).replace(';',',')+'.')
    if (a/'acquisition_test.json').exists():
        physical=read(a/'acquisition_test.json')['contrasts'];w=physical['early_retry']['all']['outcomes']['rescued'];h=physical['late_retry']['common_stage_3']['paired'];m=physical['late_retry']['common_stage_0']['paired']
        lines+=['','## What did the retry physically repair?','',f"Early reference recovery newly gave {w['alt_lift_and_carry_no_lift']} of its {w['n']} rescued starts a measured named-target grasp and 25 mm lift. At the late fork, on {h['n']} already-held starts, carry completed {h['b']} and retry {h['a']}. On {m['n']} starts without target contact, carry completed {m['b']} and retry {m['a']}. These use privileged measurements for diagnosis."]
    if (a/'intent_check.json').exists():
        option=read(a/'intent_check.json')['effects'];overall=option['all']['signed vs direct'];novel=option['recovery_unseen']['signed vs direct']
        lines+=['','## Can the actor learn the recovery commands?','',
                'A separate ACT learned a persistent recovery mode from 55 successful source trajectories. A timing policy can switch it on once while the robot acts.',
                '',f"- The signed clock vs its direct comparator solved {describe(overall).replace(';', ',')}. They solved {novel['a']} and {novel['b']} of {novel['n']} on the three instructions absent from recovery training."]
        lookup=root/'native/intent/instruction_lookup.json'
        if lookup.exists():
            l=read(lookup)['summary']['all']
            lines.append(f"- A follow-up rule assigns one source-estimated schedule per instruction. It solved {l['lookup']}/{l['n']} using {l['calls']} interventions. Its definition followed the first test summary, and its schedules were fitted on source trials only.")
        if (a/'full_turn_check.json').exists():
            g=read(a/'full_turn_check.json')['counts']['option_to_option']
            lines.append(f"- Separate locked readouts gave {g['energy']} goals for fixed all-direction curvature, {g['context_turn']} for a context-dependent full-vector turn, and {g['context_direct']} for an equally sized direct readout. The choice of readout changed the ranking.")
    if (a/'public_foundation_release.json').exists():
        d=read(a/'public_foundation_release.json');p=d['ordinary'];act=group
        lines+=['','## Does the same intervention help a stronger motor?','',
                f"On {d['cases']} shared initial scenes, π0.5 completed {p['carry']} with fixed-ten replanning, {d['fixed5']} with fixed-five, {p['early_retry']} with the early reference retry and {p['late_retry']} with the late retry. The ACT counts at fixed ten, early retry and late retry were {act['carry vs carry']['a']}, {act['early_retry vs carry']['a']} and {act['late_retry vs carry']['a']}. Both motors used the same eligibility rule, which could fire at different ticks in their respective rollouts.",
                '', '[Compare the synchronized native trajectories](../foundation-recovery/index.html)']
    for split,title in [('old90','Original panel, exploratory'),('fresh54','Independent preregistered panel')]:
        p=a/'visibility'/f'{split}_scores.json'
        if not p.exists():continue
        if split=='old90':
            lines+=['','## Can the observations identify a held target?','',
                    'These observational probes predict simultaneous contact by both fingers on the named target at the late opportunity. Source fitting used 120 original ACT trajectories across four layouts. This measurement was kept separate from all recovery decisions.']
        v=read(p);metrics=v['result']['grasp']['all'];img=metrics['image']
        lines+=['',f"**{title}.** {img['positive']}/{img['n']} measured targets were held. The table separates ranking across all cases from ranking held and empty cases within the same instruction.",'',
                '| Observation | AUROC | Balanced accuracy | Within-instruction AUROC |','|---|---:|---:|---:|']
        for field,label in [('image','Current exterior image'),('emission','Last mixed state'),('turn','Full signed turn'),('proprio','Fingers and hand motion'),('task_time','Instruction and time')]:
            u=metrics[field]
            fmt=lambda x:'—' if x is None else f'{x:.3f}'
            lines.append(f"| {label} | {fmt(u['auroc'])} | {fmt(u['balanced_accuracy'])} | {fmt(u['within_task_pair_weighted_auroc'])} |")
        lines+=['',f"Within-instruction estimates use {img['within_task_pos_neg_pairs']} opposite-grasp pairs across {img['informative_tasks']} instructions. [Inspect the measured camera histories and uncertainty](../visibility/index.html)."]
    lines+=['','## Physical interpretation and scope','',
        '- In the earlier 90-case demonstration-tape benchmark, early reference retries rescued 23 tasks and spoiled none. On 21 of those 23 rescues the tape never achieved a 25 mm held lift. Late retries sometimes broke an already secure grasp.',
        '- Four of six recovery-calibration instructions supplied successful corrective motor commands. Two contributed zero successful examples. Three additional instructions were absent from recovery calibration. Training seeds repeat these same physical starts and share one pretrained actor.',
        '- The selectively switched branch analysis is a paired intervention estimate. Fixed-cadence ACT motor comparisons and persistent-option rollouts execute a complete policy online. All reported success predicates are native LIBERO endpoints.',
        '', '[Open the interactive reader](../index.html) · [Native evidence](native_test.json) · [Acquisition and source support](source_support.json)','']
    (root/'reader/evidence/findings.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
