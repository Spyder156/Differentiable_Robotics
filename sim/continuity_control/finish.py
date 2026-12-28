"""Render numerical conclusions and independently hash all three native studies."""
from pathlib import Path
import datetime,json,sys
import numpy as np
from protocol import checksum,save,FILTERS,MOTORS
def fmt(s):return f"{100*s['mean']:+.1f} pp [{100*s['task95'][0]:+.1f}, {100*s['task95'][1]:+.1f}]"
def add_rows(root):
    s=json.loads((root/'scores.json').read_text());a=json.loads((root/'adaptive/scores.json').read_text());items=json.loads((root/'rows.json').read_text());ad=json.loads((root/'adaptive/rows.json').read_text());prefix=json.loads((root/'prefixes.json').read_text())
    primary=s['paired']['primary']['smooth_touch minus touch_late all'];primary_rep=s['paired']['replication']['smooth_touch minus touch_late all']
    st=['# What happens when the robot sees fresh visual detail at contact?','',
        f"The same ACT motor and action budget were exercised in {s['rollouts']} native trajectories under frozen camera interventions and {a['rollouts']} more under source-trained visual gates. Each panel used 12 familiar task identities, two fresh physical start indices and the standard native task-completion flag. Both original fixed-ten baselines reproduced every archived command, measured state and sampled exterior image in a separate reference case.",'',
        '## Physical success for the frozen interventions','',
        '| Runtime camera input | Raw-trained ACT, primary | EMA-trained ACT, primary | Raw-trained ACT, replication | EMA-trained ACT, replication |','| --- | ---: | ---: | ---: | ---: |']
    for f in FILTERS:
        vals=[s['tables'][scope][m+'_'+f]['success']for scope in ('primary','replication')for m in MOTORS];st.append('| '+f.replace('_',' ')+' | '+' | '.join(f"{int(x['sum'])}/{x['n']}"for x in vals)+' |')
    st+=['',f"The primary on-contact versus twenty-controls-later intervention on the EMA-trained policy yielded {primary['wins']} wins and {primary['losses']} losses on paired starts. The change in native success was {fmt(primary['change'])}, with an empirical 95% task-cluster bootstrap interval. Resampling twelve observed task identities produces a zero-width interval whenever all paired outcomes agree; prevalence of a benefit on untested tasks remains uncertain. The second fit yielded {primary_rep['wins']} wins and {primary_rep['losses']} losses ({fmt(primary_rep['change'])}).",'']
    for m in MOTORS:
        v=s['paired']['primary'];st.append(f"- {m.capitalize()}-trained, continuous EMA minus unfiltered camera: {fmt(v[m+'_ema minus raw all']['change'])}. Three-tick delay minus unfiltered camera: {fmt(v[m+'_delay3 minus raw all']['change'])}. Pure delay and the quarter-rate EMA share a three-control mean lag.")
    st+=['',f"The paired training-by-deployment-filter interaction was {fmt(s['cross_training']['primary']['interaction'])}. This compares the change induced by continuous smoothing on the raw-trained motor with the change from the same input substitution on the EMA-trained motor.",'','## Did the restored images actually enter a plan?','']
    for condition in ('touch','close'):
        for m in MOTORS:
            modes=s['paired']['primary'];e=modes[m+'_'+condition+' minus '+condition+'_late eligible'];b=modes[m+'_'+condition+' minus '+condition+'_late equal_exposure']
            st.append(f"- {m.capitalize()}-trained ACT at {condition}: {e['change']['n']if e['change']else 0}/24 starts exposed an ACT query to restored frames. In {b['change']['n']if b['change']else 0} starts early and delayed runs had the same positive pulse length, number of affected calls, fully restored calls and count of restored observations consumed. On that realized-exposure subset, early minus delayed was {fmt(b['change'])if b['change']else 'unavailable'}.")
    from collections import Counter
    import re
    first=Counter()
    for trial in items:
        if trial['seed']==11:
            geometries=trial['conditions']['smooth_touch']['first_touched_geometry']
            names=sorted({re.sub(r'_1_g[0-9]+$','',name).replace('_',' ')for name in geometries})
            first[', '.join(names)if names else 'none']+=1
    st+=['','First contacted geometry in the primary EMA-trained condition was '+', '.join(f'{name} ({n})'for name,n in first.most_common())+'. This reports collision identity as exposed by the simulator. The trigger used the same binary contact input for every identity.']
    q=[p for p in prefix if p['motor']=='smooth' and p['condition']=='touch' and p['case'].endswith('_s11') and p['first_changed_query_support']]
    if q:st+=['',f"On the {len(q)} immediate-touch primary queries that consumed fresh input, the first returned open-loop proposal changed in translation by mean {np.mean([p['first_changed_query_translation_mae']for p in q]):.4f} per normalized arm coordinate. Its gripper request differed on {sum(p['first_changed_query_gripper_disagreements']for p in q)}/{sum(p['first_changed_query_support']for p in q)} observed slots. Both policies were in the same native state when making their first affected plan."]
    st+=['','The tactile signal covers finger contact with any external geometry, including fixtures. Bilateral occupancy and increased object height are intermediate physical observations. LIBERO supplies the success criterion. The two pulse rules use the same 16-frame allowance and planner phase; native early termination can change their realized exposure. All paired starts remain in the primary comparison.','',
         '## Does learning the restoration improve control?','',
         'A per-region actuator blends raw-minus-EMA camera innovation back into the uninterrupted EMA. The DINO encoder and the ACT motor are frozen. The fitting loss passes through the original deterministic ACT action proposal, supervising its next ten commands on 1,183 source demonstrations. The visual+sensor model also receives current and previous measured wrist/finger state and its own last issued command. Its native input contains no simulator contact label. The optimal constant control was selected with additional source-validation scalar grid candidates.','',
         '| Fresh deployment condition | Primary successes | Independent fit successes |','| --- | ---: | ---: |']
    for mode in ('raw_reference','ema_reference','unfiltered','constant','visual','sensor','mean_sensor'):
        vp=a['tables']['primary'][mode]['success'];vr=a['tables']['replication'][mode]['success'];st.append(f"| {mode.replace('_',' ')} | {int(vp['sum'])}/{vp['n']} | {int(vr['sum'])}/{vr['n']} |")
    for scope in ('primary','replication'):
        p=a['paired'][scope]['sensor minus constant'];m=a['paired'][scope]['sensor minus mean_sensor']
        st+=['',f"{scope.capitalize()}: learned sensor+visual gate versus the fitted constant gave {p['wins']} paired wins, {p['losses']} losses and {fmt(p['change'])}. Against its own fixed per-region validation mean it gave {m['wins']} wins, {m['losses']} losses and {fmt(m['change'])}."]
    for seed,scope in [(11,'primary'),(22,'replication')]:
        w=a['fits'][f'sensor_{seed}'];t=a['tables'][scope]['sensor'];st.append(f"- Seed {seed}: source-validation mean fraction of raw innovation admitted {np.mean(w['regional_source_mean']):.3f}; native mean {t['gate_mean']['mean']:.3f}, within-region temporal standard deviation {t['temporal_variation']['mean']:.3f}. The deployed best fitted constant admits {np.mean(a['fits'][f'constant_{seed}']['regional_source_mean']):.3f}.")
    hpath=root/'adaptive/headroom.json'
    if hpath.exists():
        h=json.loads(hpath.read_text());st+=['','A hindsight source-validation diagnostic applies every candidate visual bandwidth to identical recorded histories and selects the next ten-action proposal using future expert commands. It bounds imitation error for that finite proposal set.']
        for seed,dg in h['seeds'].items():
            q=dg['deployed_command_mae'];st.append(f"- Seed {seed}: mean deployed command MAE {q['means']['constant']:.4f} at the fitted constant, {q['means']['sensor']:.4f} with the trained adaptive gate, and {q['per_window_oracle']:.4f} when the future expert sequence chooses its preferred static gain independently per window.")
    st+=['','## Scope and audit','',f"{s['pulse_prefixes']} pulse interventions were checked against continuous smoothing through the earliest action launch that could receive a changed image. The audit checked {s['matched_prefix_controls']:,} applied prefix controls with {len(s['prefix_mismatches'])} flagged comparisons. The independent learned panel checked {a['shared_first_action_blocks']} same-motor first-action blocks with {len(a['prefix_mismatch'])} mismatches. All native starts and file hashes are archived. This is a test of camera bandwidth in a fixed-ten ACT policy. The 17×32 source-PCA DINO cells are distinct from the project's full INERTIA frame encoder and its separate learned action-boundary experiments.",'',
        '[Architecture and outcome figure](visual_bandwidth.pdf) · [Interactive camera and contact replay](index.html) · [Learned regional gains and camera replay](adaptive/index.html) · [Complete intervention statistics](scores.json) · [Learned results](adaptive/scores.json) · [Reference parity](sentinel.json).']
    utility=root/'utility/scores.json'
    if utility.is_file():
        v=json.loads(utility.read_text());sources=json.loads((root/'utility/sources.json').read_text());st+=['','## Can explicit action utility choose the bandwidth?','',
          f"Two frozen EMA-trained ACT motors each generated six genuinely alternative ten-action plans at {sources['training_windows']:,} source queries. The utility reader saw the relative error against the same ten demonstrated commands. It used {sources['calibration_windows']} queries from whole reserved source episodes for global calibration; {sources['audit_windows']} queries from other episodes provided a source audit. At native deployment it chose one bandwidth before one ACT call.",'',
          '| Controller | Primary successes | Replication successes |','| --- | ---: | ---: |']
        for arm in ('raw_reference','ema_reference','source_best','continuous','utility_visual','utility_sensor','frequency'):
            q=v['tables']['primary'][arm]['success'];t=v['tables']['replication'][arm]['success'];st.append(f"| {arm.replace('_',' ')} | {int(q['sum'])}/{q['n']} | {int(t['sum'])}/{t['n']} |")
        for scope,seed in [('primary',11),('replication',22)]:
            p=v['paired'][scope]['utility_sensor minus source_best'];fq=v['paired'][scope]['utility_sensor minus frequency'];val=v['fits'][f'sensor_{seed}']['audit'];st+=['',
             f"{scope.capitalize()} utility routing versus calibrated constant: {p['wins']} paired wins, {p['losses']} losses, {fmt(p['change'])}. Versus the source-frequency clock: {fq['wins']} wins and {fq['losses']} losses. Source audit native command MAE was {val['cost']:.5f} for the learned selector, {val['constant']:.5f} for the calibrated constant and {val['oracle']:.5f} for a hindsight selector with access to the future expert actions."]
        for seed,comp in v['source_action_components'].items():
            st.append(f"- Seed {seed}: visual bandwidth changed the gripper mismatch count in {comp['queries_with_gripper_error_change']}/{comp['query_windows']} held-out queries. Across {comp['gripper_slots']:,} future gripper commands, the constant accumulated {comp['constant']['gripper_errors']} errors, the causal utility router {comp['causal_utility']['gripper_errors']}, and the hindsight choice {comp['hindsight']['gripper_errors']}.")
        st+=['',f"All {v['rollouts']} additional physical runs were completed, with one actual ACT proposal per decision and {v['native_queries']:,} recorded launches. Across {v['first_plan_checks']} same-motor initial action-block comparisons, {len(v['first_plan_mismatches'])} were flagged. The utility panel used new initial states 24 and 43. Its touch and height diagnostics cover the recorded pre-action observations; actual native task success also includes the final control. The previously observed validation oracle motivated this additional prospectively frozen study.",'','[Inspect the actual single-query camera choices](utility/index.html) · [Utility paired scores](utility/scores.json).']
    (root/'FINDINGS.md').write_text('\n'.join(st)+'\n')
def audit(root):
    p=root/'design.json';d=json.loads(p.read_text())
    for f,h in d['files'].items():assert checksum(root/f)==h
    ad=json.loads((root/'adaptive/protocol.json').read_text())
    for f,h in ad['code'].items():assert checksum(root/'adaptive/code'/f)==h
    for folder,n in [('native',504),('adaptive/native',252),('sentinel',2)]:assert len(list((root/folder).glob('*.npz')))==n
    s=json.loads((root/'scores.json').read_text());a=json.loads((root/'adaptive/scores.json').read_text())
    for k,h in s['receipts'].items():assert checksum(root/'native'/(k+'.npz'))==h
    for k,h in a['files'].items():assert checksum(root/'adaptive/native'/(k+'.npz'))==h
    u=json.loads((root/'utility/scores.json').read_text());ud=json.loads((root/'utility/protocol.json').read_text())
    assert u['rollouts']==252 and len(list((root/'utility/native').glob('*.npz')))==252 and len(list((root/'utility/sentinel').glob('*.npz')))==2
    for f,h in ud['code'].items():assert checksum(root/'utility/code'/f)==h
    for k,h in u['files'].items():assert checksum(root/'utility/native'/(k+'.npz'))==h
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/dev/shm/continuity-matplotlib')
    from overview import render as draw_overview
    from viewer import render as draw_landing
    draw_overview(root)
    draw_landing(root)
    add_rows(root);files={}
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if p.is_file()and rel.parts[0] not in ('channels','joint_fit','joint_channels')and not any(k in ('logs','__pycache__')for k in rel.parts)and p.name not in ('verified.json','complete')and p.suffix!='.part':files[str(rel)]=checksum(p)
    save(root/'verified.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,native=1008,reference=4,gate_fits=6,utility_fits=4,utility_first_plan_flags=len(u['first_plan_mismatches']),main_prefix_flags=len(s['prefix_mismatches']),adaptive_prefix_flags=len(a['prefix_mismatch'])))
    (root/'complete').write_text(checksum(root/'verified.json')+'\n')
if __name__=='__main__':audit(Path(sys.argv[1]))
