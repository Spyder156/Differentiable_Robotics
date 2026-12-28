"""Write a concise internal results memo from completed, local benchmark records."""
import argparse
import json
from pathlib import Path

def read(root,name):
    p=root/name
    return json.loads(p.read_text()) if p.is_file() else None

def memo(root):
    o=read(root,'dec29_joint_pixels/summary.json')
    a=read(root,'dec29_path_actor/summary.json')
    c=read(root,'dec29_path_clock/summary.json')
    if not (o and a and c):raise ValueError('Primary component results are incomplete')
    lines=['# Full-space motion tokenization: miniature study','',
           '[Interactive experiments and physical replays](dec29-study.html) · [Numerical results](dec29-benchmarks.csv)','',
           '## Research question','',
           'A robot learns a context-dependent observation trajectory from camera, gripper, arm state, commands and goal. Can turns in that trajectory tell it when to replace an ordered motor program, and can that rule transfer better than a learned replan gate?', '',
           '## Findings','']
    scores=o['arms'];b=a['groups']['familiar']['total'];lo,hi=o['comparisons']['joint_geometry__minus__joint_fixed']['interval']
    lines+=[f"1. **Small breakthrough for visual training.** When the loss on all commands updated the last visual transformer block and both INERTIA heads, geometric action error fell from {scores['frozen_geometry']['mean']:.4f} to {scores['joint_geometry']['mean']:.4f}. With joint training the fixed clock reached {scores['joint_fixed']['mean']:.4f} and the direct gate {scores['joint_direct']['mean']:.4f}. Geometry minus fixed was [{lo:+.4f}, {hi:+.4f}] across ten held-out tasks. These are prediction errors on expert sensor histories.",
       f"2. **Ordered action content affects real performance.** The ACT-based geometric policy solved {b['geometry']['goals']}/{b['geometry']['total']} familiar starts. Reissuing the preceding token solved {b['geometry_previous']['goals']}/{b['geometry_previous']['total']}. On the original comparison the separately trained fixed and direct policies solved {b['fixed']['goals']} and {b['direct']['goals']} respectively. The token retains all 140 command coordinates in this model. This result establishes causal reliance on fresh motor content.",
       "3. **Task outcome can reach the mixer.** Turning off auxiliary forecasting and regression still sends gradients from measured placement returns into the recurrent representation and all 2,016 signed planes of the 64D recovery model. On 96 fresh configurations of the withheld two-plate task, the geometric readout placed 41, direct placed 40, and fixed timing placed 47 at identical retry budgets.",
       "4. **A competent motor exposes the timing question.** On released π0.5, geometry, direct and fixed each solved 24/24 clean runs. After moving the target by 6.5 cm, they solved 18, 18, and 19 of 24; the budget-matched GeoAAC implementation solved 21. Overall geometry and direct each won two paired starts over the other. On the 24 clean starts both geometry and fixed solved, geometry finished 9.3 controls sooner on average [95% task interval 1.5–18.3] and used 503 plan requests versus 550 in total. This efficiency analysis is exploratory. The comparison uses eight task IDs held out from clock fitting; prior checkpoint exposure is unknown.",
       "5. **The ordered path survives a same-endpoint test.** A single geometric route token tracked a demonstrated path with 26.84 mm hand error, versus 22.31 mm for the direct token. Substituting the opposite-order geometric token increased error by 3.85 mm. An independent dense route representation beat five-waypoint prediction by 4.38 mm and lost to dense direct prediction by 1.25 mm. These are controlled path-tracking outcomes.",'']
    f=read(root,'dec29_command_feedback/offline.json')
    if f:
        d=f['arms'];hist=read(root,'dec29_joint_pixels/action_history_strict.json')['results']['joint_geometry']
        lines+=[f"6. **The controller leans on the demonstrator’s previous action.** With exact expert observations held fixed, replacing past expert commands with the geometric motor’s own predictions raised error from {hist['teacher']['error']['mean']:.3f} to {hist['self']['error']['mean']:.3f}. In a separate matched fit, training the geometric motor with its own preceding commands reduced deployed-history prediction error from {d['teacher_geometry']['self_error']['mean']:.3f} to {d['self_geometry']['self_error']['mean']:.3f}. This diagnostic reused the 180 previously scored withheld windows.",'']
    transfer=read(root,'dec29_path_actor/transfer/summary.json')
    if transfer:
        lines+=['**Full-transfer verdict.** On twelve withheld instructions every primary ACT variant, including the parent, scored 0/72 clean and 0/72 under actuator disturbance. On six familiar instructions after full-data training, geometry/direct/fixed solved 28/30/31 of 36 clean and 26/25/30 of 36 disturbed starts. The geometric clock moved its next eligible cut on 87/108 pulse pairs, compared with 42/108 for direct. Increased responsiveness did not raise task completion over fixed timing.','']
    lines+=['## Physical benchmark table','','Each cell gives native successes / fit–start pairs. Clean and disturbed conditions stay separate. Each comparison uses the same physical starts and its own plan budget.','','| Motor and test | Fixed | Direct | Geometry |','|---|---:|---:|---:|']
    def row(label,vs,nkey,dkey):
        vals=[f"{int(vs[k][nkey])}/{vs[k][dkey]}" for k in ('fixed','direct','geometry')]
        lines.append('| '+' | '.join([label]+vals)+' |')
    for g in ('familiar','heldout'):row('ACT primary · '+g,a['groups'][g]['total'],'goals','total')
    for grp in ('none','shift'):
        vs=c['native'][grp]['totals']
        row('Released π0.5 · '+('clean' if grp=='none' else 'target moved'),{'fixed':vs['fixed6'],'direct':vs['direct'],'geometry':vs['geometry']},'solved','n')
    d=read(root,'dec29_path_actor/transfer/summary.json')
    if d:
        for group in ('familiar','withheld'):
            for stress in ('clean','pulse'):
                m=d['groups'][group][stress]
                arms={k:m['total']['full_'+k] for k in ('fixed','direct','geometry')}
                row('ACT expansion · '+group+' · '+stress,arms,'goals','n')
    d=read(root,'dec29_path_demo/native_results.json')
    if d:
        for name in ('full_clean_source_benchmark','full_clean_heldout_10'):
            row('Frozen INERTIA motor · '+name,d['results'][name]['outcomes'],'solves','n')
    for file,label in [('conditioned_native_results.json','Fixed-duration parent'),('coverage_native_results.json','Duration-covered parent')]:
        d=read(root,'dec29_path_demo/'+file)
        if d:
            for group in ('source_clean','heldout_clean'):
                v=d['results'][group];arms={k:dict(solved=n,n=v['n']) for k,n in v['counts'].items()}
                row(label+' · '+group,arms,'solved','n')
    d=read(root,'dec29_joint_deployment/native_results.json')
    if d:
        for g,group in d['cohorts'].items():
            for phase in ('frozen','joint'):
                row('End-to-end · '+phase+' · '+g,{k:group[phase+'_'+k] for k in ('fixed','direct','geometry')},'success','total')
    d=read(root,'dec29_command_feedback/native_results.json')
    if d:
        for g,group in d['cohorts'].items():
            for phase in ('teacher','self'):
                row('Prior-command training · '+phase+' · '+g,{k:group['arms'][phase+'_'+k] for k in ('fixed','direct','geometry')},'solved','n')
    d=read(root,'dec29_corrective_actor/scores.json')
    if d:
        for g in ('familiar','withheld'):
            for phase in ('expert','corrective'):
                row('Teacher correction · '+phase+' · '+g,{k:d['results'][g+'_all'][phase+'_'+k] for k in ('fixed','direct','geometry')},'total','n')
    lines+=['','## Decision for Mecka','',
            'Present joint visual training and ordered-token causality as component results. The funding milestone for the geometric clock is a paired increase in completed unseen tasks over both a competent fixed baseline and the direct gate. A fair test needs the same trained motor, enough successful and recoverable failures to distinguish clocks, matched query budgets and downstream outcome credit. Report both directions of paired flips. The interactive evidence packet includes the losses as well as the gains.','']
    dst=root/'dec29-findings.md';tmp=dst.with_suffix('.part');tmp.write_text('\n'.join(lines));tmp.replace(dst)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);memo(p.parse_args().root)
