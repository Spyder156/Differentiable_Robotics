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
    if (a/'stale_control.json').exists():
        d=read(a/'stale_control.json');lines+=['','## How much does refreshing the sensory history matter?','',
            'The stale branch queries the original ACT on its previous history and starts its previous plan over. Both alternatives make the same extra query at the same opportunity.','']
        for phase,p in d['panels'].items():
            lines.append('- **'+phase.title()+'**. Fresh history vs stale history reached '+describe(p['groups']['all']['fresh vs stale']).replace(';',',')+'.')
    if (a/'acquisition_test.json').exists():
        physical=read(a/'acquisition_test.json')['contrasts'];w=physical['early_retry']['all']['outcomes']['rescued'];h=physical['late_retry']['common_stage_3']['paired'];m=physical['late_retry']['common_stage_0']['paired']
        lines+=['','## What did the retry physically repair?','',f"Early reference recovery newly gave {w['alt_lift_and_carry_no_lift']} of its {w['n']} rescued starts a measured named-target grasp and 25 mm lift. At the late fork, on {h['n']} already-held starts, carry completed {h['b']} and retry {h['a']}. On {m['n']} starts without target contact, carry completed {m['b']} and retry {m['a']}. These use privileged measurements for diagnosis."]
    lines+=['','## Physical interpretation and scope','',
        '- In the earlier 90-case demonstration-tape benchmark, early reference retries rescued 23 tasks and spoiled none. On 21 of those 23 rescues the tape never achieved a 25 mm held lift. Late retries sometimes broke an already secure grasp.',
        '- Four of six recovery-calibration instructions supplied successful corrective motor commands. Two contributed zero successful examples. Three additional instructions were absent from recovery calibration. Training seeds repeat these same physical starts and share one pretrained actor.',
        '- The selectively switched branch analysis is a paired intervention estimate. Fixed-cadence ACT motor comparisons and persistent-option rollouts execute a complete policy online. All reported success predicates are native LIBERO endpoints.',
        '', '[Open the interactive reader](../index.html) · [Native evidence](native_test.json) · [Acquisition and source support](source_support.json)','']
    (root/'reader/evidence/findings.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
