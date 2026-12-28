"""Verify the corrective study, summarize native evidence and write the final receipt."""
from pathlib import Path
import collections,datetime,json,sys
import numpy as np
from register import sha,write

def finish(root):
    protocol=json.loads((root/'protocol.json').read_text());d=json.loads((root/'scores.json').read_text());fit={}
    assert len(list((root/'source').glob('*.npz')))==24 and len(list((root/'validation').glob('*.npz')))==6 and len(list((root/'test').glob('*.npz')))==140
    for f in sorted((root/'models').glob('*.json')):
        v=json.loads(f.read_text());assert v['model_sha']==sha(f.with_suffix('.pt')) and v['protocol']==sha(root/'protocol.json');fit[v['model']]=v['source_validation']
    assert len(fit)==18
    ins={}
    for line in (root/'implementation.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(root/p)==h;ins[p]=h
    for f,h in protocol['files'].items():
        if (root/'teacher'/f).exists():assert sha(root/'teacher'/f)==h
    s=['# Can an INERTIA motor learn from its own deviations?','',
       'Three source tasks produce the training and validation trajectories. On half the source branches the frozen student temporarily drives. The fixed-ten ACT teacher then observes exactly where the robot ended up and demonstrates a recovery. The trained students have the same full visual input, gripper information, initialization and two-token budget.','',
       '## What changed in the data','']
    for a in ('expert','mixed'):
        rows=[r for r in d['source']if r['arm']==a and r['split']=='source']
        s.append(f"- {a.capitalize()} roll-ins ended with {sum(r['success']for r in rows)}/{len(rows)} native task completions, over {sum(r['ticks']for r in rows):,} controls. The cold motor physically executed {sum(r['student_ticks']for r in rows):,} controls; the teacher took over {sum(r['takeovers']for r in rows)} times.")
    for kind,r in d['supervision'].items():s.append(f"- {kind.capitalize()} training drew from {r['windows']} distinct 24-step windows, containing {r['label_positions']:,} labeled positions and {r['unique_labeled_physical_ticks']:,} unique physical teacher ticks. Of the windows, {r['post_student_windows']} followed a student departure.")
    s.extend(['','## Real task completion','',
     '| Policy | Familiar, seed 11 | Withheld, seed 11 | Familiar, all matched fits | Withheld, all matched fits |','| --- | ---: | ---: | ---: | ---: |'])
    for arm in ('teacher','cold_fixed','expert_fixed','corrective_fixed','expert_direct','corrective_direct','expert_geometry','corrective_geometry'):
        vals=[]
        for ss in ('11','all'):
            for roster in ('familiar','withheld'):
                rr=d['results'][roster+'_'+ss][arm];vals.append(f"{int(rr['total'])}/{rr['n']}")
        s.append('| '+' | '.join([arm.replace('_',' '),*vals])+' |')
    s.extend(['','Each of the 10 new physical starts has its own ACT and cold control. The all-fit columns repeat those same two controls for pairing with each assigned trained seed. Six familiar and four withheld starts received seed 11. The other fits ran on one initial state from each task.','',
            '## Nominal versus corrective supervision',''])
    for g in ('familiar','withheld'):
        for k in ('fixed','direct','geometry'):
            v=d['paired'][g+'_all']['corrective_'+k+' minus expert_'+k]
            s.append(f"- {g.capitalize()}, {k} clock. The task-balanced change in success is {100*v['task_mean']:+.1f} percentage points, with a task-resampling interval of [{100*v['task95'][0]:+.1f}, {100*v['task95'][1]:+.1f}]. This scope covers {v['tasks']} task identities.")
    s.extend(['','## Validation on actual recovery histories','',
       '| Clock | Teacher-only on expert visits | Corrective on expert visits | Teacher-only on recovery visits | Corrective on recovery visits |','| --- | ---: | ---: | ---: | ---: |'])
    for k in ('fixed','direct','geometry'):
        vals=[np.mean([fit[f'{a}_{k}_{seed}'][v]['loss']for seed in (11,22,33)]) for v in ('expert','validation_mixed')for a in ('expert','corrective')];s.append('| '+k+' | '+' | '.join(f'{v:.4f}'for v in vals)+' |')
    s.extend(['','The validation measure combines ordered native action supervision with the auxiliary 18-action teacher proposal loss. A decrease indicates closer imitation on that distribution. Native task completion independently measures whether that helps the robot finish. The transfer suite contains two longer tasks; its rates describe this finite roster.','',
              f"All {d['native_rollouts']} evaluation trajectories were archived. The audit compared {d['shared_control_prefix_observations_compared']:,} camera-and-proprio observations reached by the same action prefix, with {sum(a['shared_prefix_mismatches']for v in d['starts'] for a in v['arms'].values())} mismatches. Every complete student block met its two-query budget.",'',
              '[Open the synchronized native camera records](index.html) · [Registered design](protocol.json) · [Full paired results](scores.json) · [Exact sampled source windows](sampling.json).'])
    commands=json.loads((root/'command_validation.json').read_text())
    s.extend(['','## Gripper transition timing','',
              'The validation previous-action channel contains the command actually applied in the stored trajectory. A one-control delay can therefore score well in a tolerance window. Native deployment instead receives its own issued command. The direction-specific score matches open-to-close and close-to-open events one-to-one within each 24-tick window.'])
    for which,tag in [('Nominal','expert'),('Post-takeover','validation_mixed')]:
        support=commands['actual_event_support'][tag]
        s.append(f"\n{which} validation had {support['unique_recorded_events']} distinct recorded transitions and {support['overlapping_event_exposures']} overlapping-window event exposures.")
        for arm in ('expert','corrective'):
            vals=[v for k,v in commands['models'][tag].items() if k.startswith(arm+'_')]
            events=lambda radius:[v['event_timing'][str(radius)]for v in vals]
            rec=lambda a:sum(r['matched']for r in a)/max(1,sum(r['reference']for r in a))
            a=events(2);delay=sum(r['matched']*(r['mean_lag'] or 0.)for r in a)/max(1,sum(r['matched']for r in a))
            s.append(f"- {arm.capitalize()} training. Exact event recall {100*rec(events(0)):.1f}%, within two controls {100*rec(a):.1f}%, mean delay among matched events {delay:+.2f} controls pooled across three clocks and three fitted seeds.")
    s.append('\n[See every event, per-seed precision/recall and action-component errors](command_validation.json).')
    s.extend(['','## Autonomous gripper requests','',
              'These are actual issued controls on the six familiar starts at seed 11. Each policy receives its own prior command. A close request by itself says nothing about contact or a successful placement.','',
              '| Policy | Starts with a close request | Native successes | Mean sign changes per run |','| --- | ---: | ---: | ---: |'])
    for k in ('teacher','cold_fixed','expert_fixed_11','corrective_fixed_11','expert_direct_11','corrective_direct_11','expert_geometry_11','corrective_geometry_11'):
        vals=[v['arms'][k]for v in d['starts']if not v['case'].startswith('10_')]
        s.append(f"| {k.replace('_',' ')} | {sum(v['first_close'] is not None for v in vals)}/{len(vals)} | {sum(v['success']for v in vals)}/{len(vals)} | {np.mean([v['gripper_switches']for v in vals]):.1f} |")

    (root/'FINDINGS.md').write_text('\n'.join(s)+'\n')
    files={}
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if p.is_file() and 'logs' not in rel.parts and '__pycache__' not in rel.parts and '.rsync-partial' not in rel.parts and p.name not in ('verified.json','complete') and p.suffix!='.part':files[str(rel)]=sha(p)
    write(root/'verified.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source=24,validation=6,native=140,models=18,implementation=ins,files=files))
    (root/'complete').write_text(sha(root/'verified.json')+'\n')
if __name__=='__main__':finish(Path(sys.argv[1]))
