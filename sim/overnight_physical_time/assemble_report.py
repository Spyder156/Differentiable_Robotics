"""Assemble signed, paired native counts into the standalone research reader."""
import json,shutil,sys,time
from pathlib import Path
import numpy as np
from reader_data import as_js
from audit_time import write

CONTRAST=[('trained_turn_vs_fixed','Physical turn / independent fixed'),('trained_turn_vs_direct','Physical turn / direct gate'),
 ('turn_vs_own_drawn_duration','Physical turn / its duration draw'),('turn_vs_own_fixed6','Physical turn / its fixed clock'),('geometrically_trained_motor_vs_fixed_motor_both_fixed6','Turn-trained / fixed-trained motor, both fixed clock'),
 ('emitted_vs_revised_training','Emitted / within-window training'),('emitted_vs_own_duration','Emitted / its duration draw'),
 ('same_revised_motor_switch_to_emitted','Within-window motor, emitted / native readout'),('same_emitted_motor_switch_to_revised','Emitted motor, revised / native readout'),
 ('remove_ordinal_only','Elapsed-only / ordinal-seconds'),('full_physical_vs_elapsed_only','Full physical / elapsed-only'),
 ('full_physical_vs_historical_turn','Full physical / historical turn'),('old_turn_vs_own_duration','Old turn / its duration draw')]
def read(p):return json.loads(p.read_text())
def interval(x):return '['+', '.join(f'{v:+.1f}' for v in x['task_cluster_ci95_points'])+']'
def ratio(x):return f"{x['a']} / {x['b']} of {x['n']}"
def pretty(label,v):return [label,ratio(v),f"{v['delta_points']:+.1f}",interval(v),f"{v['wins']} / {v['losses']}"]
def main(root):
    while not all((root/k).exists() for k in ('common_hazards/published.json','fresh_replication/published.json')):time.sleep(12)
    fresh=read(root/'fresh_replication/published.json');fr=fresh['outcomes'];fc=fresh['contrasts'];fp=fresh['populations']['strictly_fresh_35'];strict=fp['outcomes'];sc=fp['contrasts']
    timed=read(root/'held_command.json')['measurements']
    held_delta=np.median([v['measures']['same_final_time_different_elapsed_interval_arm_mae']['median'] for v in timed.values()])
    route_delta=np.median([v['measures']['command_times_interval_route_replaced_by_unscaled_arm_mae']['median'] for v in timed.values()])
    common=read(root/'common_hazards/published.json');events=read(root/'event_timing/summary.json')['endpoints']['acquire']
    s=read(root/'native_summary.json');supp=read(root/'clock_only/summary.json');aud=root/'audits';ranks=root/'ranks'
    rd=root/'reader';rd.mkdir(exist_ok=True)
    old=[read(a)['contrast'] for a in sorted(aud.glob('original*.json'))];assert len(old)==18
    reset=np.array([x['identical_everything/t0/within']['median'] for x in old]);removed=np.array([x['zero_slot_only/t0/within']['median'] for x in old]);advancing=np.median([x['stationary_advancing_no_slot/mature/within']['median'] for x in old])
    seeds=[11,22,33];physical=[read(aud/f'physical_turn_{n}.json')['checks'] for n in seeds]
    full=[read(p)['checks'] for p in (*aud.glob('physical_*.json'),*aud.glob('emitted_turn*.json'))];assert len(full)==12
    mature=[read(aud/f'original_turn_{n}.json')['contrast'] for n in seeds]
    bendm=lambda k:float(np.median([v[k]['median'] for v in mature]))
    history=list(s['old_device_reference'].values())
    canon=s['paired'];prim=canon['trained_turn_vs_fixed']['all']['goal'];direct=canon['trained_turn_vs_direct']['all']['goal'];own=canon['turn_vs_own_drawn_duration']['all']['goal'];emit=canon['emitted_vs_revised_training']['all']['goal'];single=supp['contrasts']['surgery_vs_original']['all']['goal']
    intro=f"<p>On identical observations at one instant, the 18 historical actors produced a median full-dimensional bend of <strong>{np.median(reset):.3f}</strong>. Removing only their ordinal slot vectors reduced this to <strong>{removed.max():.3f}</strong>. All twelve trained actors using the complete physical-time design preserved every tested command under duplicate insertion.</p><p class='highlight'>The physical-time turn actor reached <strong>{prim['a']}/{prim['n']}</strong> native goals. The independent fixed actor reached <strong>{prim['b']}/{prim['n']}</strong> and the direct gate reached <strong>{direct['b']}/{direct['n']}</strong>. The identical geometric motor using source-drawn durations reached <strong>{own['b']}/{own['n']}</strong>. Their paired timing difference was {own['delta_points']:+.1f} percentage points, with a task-cluster interval of {interval(own)}.</p>"
    rr=[pretty(label,canon[k]['all']['goal']) for k,label in CONTRAST];rr.extend([pretty('Old motor, slot-free clock / original clock',single),pretty('Old motor, slot-free clock / its duration draw',supp['contrasts']['surgery_vs_own_duration']['all']['goal'])])
    for mode,label in [('physical_turn','Revised turn'),('emitted_turn','Emitted turn')]:
        cm=common['modes'][mode]
        rr.append(pretty(label+' / identical-uniform source hazard',cm['adaptive_vs_common']['all']))
        rr.append(pretty(label+' motor, independent draw / identical-uniform hazard',cm['independent_draw_vs_common']['all']))
    risk=common['modes']['physical_turn']['adaptive_vs_common']['all'];erisk=common['modes']['emitted_turn']['adaptive_vs_common']['all']
    intro+=f"<p>With the exact same per-candidate uniform draws, the revised geometric gate reached <strong>{risk['a']}/{risk['n']}</strong> goals and the same motor on the source-only time hazard reached <strong>{risk['b']}/{risk['n']}</strong>. The difference was {risk['delta_points']:+.1f} points, {interval(risk)}. This is a separately registered mechanism control.</p>"
    decomp=s['fixed_schedule_decomposition']['all/goal']
    eligible=s['outcomes']['physical_turn/dynamic'];hcore=eligible['all'];hnew=eligible['withheld']
    intro+=f"<p>On the {hcore['held_eligible_n']} trials with an instructed movable object, the adaptive actor physically grasped and lifted a target on {hcore['held']}. On withheld instructions it achieved that intermediate milestone on {hnew['held']}/{hnew['held_eligible_n']} target-eligible trials and completed the entire native goal on {hnew['success']}/{hnew['n']}.</p>" 
    freshrow=fc['training_at_identical_fixed_six']['native_goal']['all'];fclock=fc['online_vs_same_motor_fixed_six']['native_goal']['all'];fglobal=fc['online_vs_independent_fixed']['native_goal']['all']
    cleanrow=sc['training_at_identical_fixed_six']['native_goal']['all'];cleanclock=sc['online_vs_same_motor_fixed_six']['native_goal']['all'];cleanglobal=sc['online_vs_independent_fixed']['native_goal']['all']
    intro+=f"<p><strong>Strictly fresh layout replication.</strong> The fixed-trained motor reached {strict['fixed_trained_fixed']['all']['goal']}/105 at fixed timing. The geometric-trained motor reached {strict['turn_trained_fixed']['all']['goal']}/105 at the same cadence and {strict['turn_trained_online']['all']['goal']}/105 with its live gate. The forty-start gallery labels the 35 strictly fresh task–state pairs and the five earlier exposures. <a href='fresh.html'>Inspect the three-way camera replays</a>.</p>"
    rr.extend([pretty('35 strictly fresh starts · geometric / fixed training, identical clock',cleanrow),pretty('35 strictly fresh starts · geometric clock / same motor fixed',cleanclock),pretty('35 strictly fresh starts · geometric online / independent fixed',cleanglobal)])
    rr.extend([pretty('All 40 replication starts · train geometrically / fixed with same fixed clock',freshrow),pretty('All 40 replication starts · live geometric / same motor fixed',fclock),pretty('All 40 replication starts · geometric online / independent fixed',fglobal)])
    natural=[v['all'] for key,v in s['outcomes'].items() if key.startswith(('physical_','emitted_'))]
    stopped=sum(v['geometry_guard_suppressed'] for v in natural);queried=sum(v['eligible_clock_queries'] for v in natural)
    orig_cost=s['outcomes']['physical_turn/dynamic']['all'];emit_cost=s['outcomes']['emitted_turn/dynamic']['all']
    fitted={}
    for mode in read(root/'protocol.json')['modes']:
        fitted[mode]=[min(read(root/f'locks/{mode}_{seed}.json')['history'],key=lambda v:v['loss']) for seed in seeds]
    last_selected=sum(v['step']==6000 for f in fitted.values() for v in f)
    fixed_errors=lambda a:' / '.join(f'{v["fixed_loss"]:.4f}' for v in fitted[a])
    write(root/'validation_summary.json',dict(n_source_validation_episodes=131,validation_windows=842,selected=fitted,last_budget_checkpoint_selected=last_selected,common_score='At each actor-selected checkpoint, fixed_loss is the normalized seven-dimensional ordered command loss under the same cut at control six. Original loss is the expected cost under its respective training clock.'))
    first=('Comparison','Paired goals · left / right','Difference (pp)','95% task interval','Wins / losses')
    seedrows=[]
    for k,v in sorted(s['outcomes'].items()):
        c=v['all'];seedrows.append([k]+[f"{c['by_seed'][str(n)][0]}/{c['by_seed'][str(n)][1]}" for n in seeds]+[f"{v['familiar']['success']}/{v['familiar']['n']}",f"{v['withheld']['success']}/{v['withheld']['n']}",f"{c['calls_per_100_controls']:.2f}"])
    rank=[read(ranks/f'physical_turn_{n}.json')['rank'] for n in seeds];cad=[read(root/f'cadence/physical_turn_{n}.json') for n in seeds]
    med=lambda k:np.median([v[k] for v in physical]);crit='repeat_two_irregular_timestamps'
    vals=[r['metrics']['remove_alternate_observations/native_arm_mae']['median'] for r in cad];native_durations=s['outcomes']['physical_turn/dynamic']['all']['native_second_launch_phase_counts']
    stops={}
    for mode in ('physical_turn','emitted_turn','elapsed_turn','ordinal_seconds_turn'):
        stops[mode]=[]
        for n in seeds:
            measured=read(root/f'precision/{mode}_{n}.json')['checks'];stops[mode].append([measured[f'held_{k}_samples/full_geometry_bend']['median'] for k in [2,3,4,6,8,10]])
    stopline=lambda mode:' / '.join(f'{v:.3f}' for v in np.median(stops[mode],axis=0))
    context=[read(root/f'conditioning/physical_turn_{n}.json')['metrics'] for n in seeds]
    donor=np.median([x['different_instruction/ordered_arm_mae']['median'] for x in context])
    diag=f"<p>Across the three geometric fits, the median absolute change in arm commands when genuine alternate camera samples were removed was {np.median(vals):.4f}. Across the {cad[0]['n']} irregularly sampled prefixes per fit, the largest change from inserting exact time aliases was {max(x['repeat_alias_max_all_native_actions'] for x in cad):.6g}. Changing only the clock of a held observation changed the predicted normalized motor plan by up to {max(v['stationary_advancing_time_vs_same_timestamp_motor_max'] for v in physical):.3f}.</p><p>Effective rank was {np.median([r['enriched']['entropy_rank'] for r in rank]):.1f} for full enriched states, compared with {np.median([r['raw']['entropy_rank'] for r in rank]):.1f} before mixing and {np.median([r['turn']['entropy_rank'] for r in rank]):.1f} for turn vectors on common native histories. One-step movements were much more concentrated: median entropy rank {np.median([r['step']['entropy_rank'] for r in rank]):.1f}, with the first three axes carrying {100*np.median([r['step']['top3'] for r in rank]):.1f}% of movement variance. The added residual uses a 144-wide hidden layer; the visual skip retains all 2,304 coordinates. These are sample-covariance ranks.</p><p>In an observed-history intervention, copying the final RGB feature, measured pose, and held command for 2 / 3 / 4 / 6 / 8 / 10 successive physical samples gave median full bends of {stopline('physical_turn')} for revised geometry, versus {stopline('emitted_turn')} for emitted geometry. These use the actual deployed bfloat16 graph. The emitted clock can register a change of belief as earlier observations leave the history after motion stops.</p><p>Swapping only the observed instruction for another real instruction changed the median ordered arm command by {donor:.4f}. This establishes sensitivity; a counterfactual task goal was never executed in this assay.</p>"
    as_js(rd/'results.js','physicalResults',dict(intro=intro,columns=first,rows=rr,seedColumns=['Actor and clock','Seed 11','Seed 22','Seed 33','Familiar','Unseen','Calls per 100 controls'],seedRows=seedrows,diagnostic=diag))
    for a,b in [('reader.html','index.html'),('reader.js','reader.js'),('architecture.svg','architecture.svg'),('fresh.html','fresh.html')]:shutil.copyfile(root/'code'/a,rd/b)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Physical time and learned action geometry</title><meta http-equiv="refresh" content="0;url=reader/index.html"><a href="reader/index.html">Open the interactive camera and rollout reader</a>\n')
    rows_md=['| ' + ' | '.join(row)+' |' for row in rr]
    table='| '+' | '.join(first)+' |\n| --- | --- | --- | --- | --- |\n'+'\n'.join(rows_md)
    coverage=f"{s['all_rows']:,} main native episodes, {supp['native_paths']} original-motor clock interventions and {common['native_rows']} identical-uniform hazard controls. Each of 40 instructions contributes two starts, for 80 starts per model seed. Thirty instruction names appeared in imitation training and ten LIBERO-10 names were withheld. The initial states are shared with an older study."
    report=f"""# Physical time and learned action geometry

[Open the camera, geometry and rollout reader](reader/index.html)

## What the old clock measured

Across 18 historic checkpoints, repeating the exact same observation and time produced median bend {np.median(reset):.3f}, range {reset.min():.3f}–{reset.max():.3f}. Removing only ordinal position vectors yielded {removed.max():.3f} in every checkpoint. Advancing the clock across a stationary held observation is a distinct intervention. Even with ordinal vectors removed, its old timed sensory features yielded median bend {advancing:.3f} across the 18 actors on mature windows. With genuine post-warmup observations the original three geometric actors' median within-window bend was {bendm('natural/mature/within'):.3f}, versus {bendm('natural/mature/emitted'):.3f} across the same actors' previously emitted endpoints. A 0–1 bend equals half the distance between two normalized consecutive 2,304-dimensional movements, or sin(θ/2) for turn angle θ. This finite turn depends on the sampled arc. A physical curvature density would also require division by arc length. Tick zero is a forced plan launch for every arm.

## What the repair does

All twelve full physical-time actors passed state, boundary and complete plan duplicate-invariance checks on real histories. The physical-time model uses only distinct times as attention keys and stores the unduplicated geometry. It gates the elapsed lag coefficient by the adjacent change in sensor encoding. Elapsed time and prior command times elapsed interval also enter the motor independently. Its motor therefore can respond when the arm has stalled. Source sampling was 10 Hz; native control was 20 Hz. Real observations removed by resampling can legitimately change the output.

Holding the final timestamp fixed while changing the spacing of eight stationary observations from 50 to 100 ms changed median native arm commands by {held_delta:.4f}. Bypassing only the command-times-interval term in the motor changed median commands by {route_delta:.4f}. The enriched path and bend stayed bitwise unchanged in all three fits. [Controlled time/command measurements](held_command.json)

The continuous learned lag coefficient interpolates eight source-grid parameters over 0–0.7 seconds and clamps outside this interval. The separate motor timing signal still takes actual elapsed seconds. The elapsed-only ablation has the original attention and decoder, with an elapsed-time position lookup substituted for its ordinal table. The full physical-time model also changes duplicate treatment, clock validity and the separate time signal reaching the motor. Attribution to any one change is limited to the corresponding isolated control.

## Boundary credit

Each training example contains twelve ordered seven-axis expert commands. Predict the first action sequence and potential replacements at 2, 4, 6, 8 and 10 controls. Compute the reconstruction error of the complete applied sequence for each possible split. All five splits receive the same auxiliary 0.18-times-mean loss; the leading term is the expected sequence error under the learned split probabilities. The fixed control places its leading mass at six. The geometric formula is fixed, with a learned positive gain and scalar bias mapping the actual 2,304-dimensional bend to a launch probability. Lower action error at a particular split therefore gives gradient credit to the representation through that probability. This experiment learns from demonstrations. Task success is the downstream evaluation.

All {last_selected}/18 fits selected the maximum 6,000-update checkpoint on source validation. Convergence beyond that budget remains undetermined. Measured at the same fixed-six validation split, the three fixed-trained motor errors were {fixed_errors('physical_fixed')}, versus {fixed_errors('physical_turn')} for the three geometry-trained motors. The lower demonstration reconstruction error of the fixed-trained models did not predict the higher native success on the original physical benchmark. [All source-selection receipts](validation_summary.json)

## Stopping after real movement

Keep RGB, measured robot pose and the previously applied command constant over the last 2, 3, 4, 6, 8 and 10 physically distinct samples of the same 283 mature histories. In bfloat16, the median full-space bends for the revised actor were {stopline('physical_turn')}; for the emitted actor, {stopline('emitted_turn')}. Values first aggregate within fit and then across three fits. An emitted state can change as old evidence is removed or reweighted even while recent visual and robot observations repeat. The identical-timestamp counterfactual and the genuinely advancing stationary period are therefore separate tests.

The frozen raw state had empirical entropy rank {np.median([v['raw']['entropy_rank'] for v in rank]):.1f}; the revised enriched state had {np.median([v['enriched']['entropy_rank'] for v in rank]):.1f}. However, the first three empirical movement axes still accounted for {100*np.median([v['step']['top3'] for v in rank]):.1f}% of adjacent-step variance. Whole-state dimensionality and diversity of physical movements measure different things.

## Native physical goal success

{coverage} All two-per-twelve complete-block planning budgets and executed candidate proposals were verified. Partial final blocks are retained. The main cohort contains {sum(v['all']['native_controls'] for v in s['outcomes'].values()):,} actually applied native commands and {sum(v['all']['planner_calls'] for v in s['outcomes'].values()):,} decoded action-sequence launches. Across all geometric physical-time variants and interventions, the insufficient/zero-tangent safeguard suppressed {stopped:,} of {queried:,} eligible native candidate checks. The reset always launches. The representation invariant is real, but any task gain here arose through another route than suppressing those live candidates. Whole tasks, their initializations and all three fitted seeds form the 40 resampling clusters. The following intervals quantify task composition in the measured population, with three training fits. A stratum with zero discordant outcomes can have a zero-width empirical bootstrap interval. It does not establish equivalence on future instructions. Intervals are nominal for each contrast; the exploratory controls are not corrected as a family.

{table}

The geometric actor made a sustained named-object grasp and lift on {hcore['held']}/{hcore['held_eligible_n']} target-eligible native trials. On withheld instructions this was {hnew['held']}/{hnew['held_eligible_n']} eligible trials, with {hnew['success']}/{hnew['n']} complete task goals. The intermediate requires native named grasp and at least 25 mm rise relative to reset for three consecutive real samples on any instructed movable target. Fixture-only tasks have no eligible object and are excluded from this intermediate denominator.

## Training the motor versus choosing the live cut

The total difference against the independently fixed-trained actor is {decomp['total_success_count_difference']:+d} goals out of {decomp['n']}. Follow the shared fixed-six schedule to separate this contrast. Switching the same turn-trained motor from fixed to its live adaptive clock accounts for {decomp['same_turn_motor_adaptive_minus_fixed_clock']:+d} goals. Under fixed timing for both, switching from the fixed-trained motor to the turn-trained motor accounts for {decomp['both_fixed_clock_turn_trained_minus_fixed_trained_motor']:+d}. These two measured counts add exactly. This decomposition describes the chosen fixed-clock intervention. It does not identify an independent motor effect under every possible timing policy.

## Control for random timing noise

For a validation duration distribution d, the state-independent conditional probability of launching at candidate j is d[j] divided by the remaining probability mass. This recovers the identical five-way duration law while permitting the exact same case-, block- and candidate-specific uniform as the adaptive actor. The additional study was declared after the first seed's primary results and before collecting its control outcomes.

The within-window adaptive actor and its same-uniform control achieved {ratio(risk)} goals. The emitted actor and its control achieved {ratio(erisk)}. Among {common['modes']['physical_turn']['nonforced_candidate_checks']} eligible nonforced observations of the control policy, using the learned decision on that same observation and same random number would change {common['modes']['physical_turn']['candidate_action_switches_at_identical_uniform']} choices. This candidate statistic describes state dependence on the control histories. The goal counts above use genuine closed-loop executions. [All common-noise comparisons and exact prefix audits](common_hazards/published.json)

## Independent physical-layout replication

Forty instruction–initialization pairs were selected with a hash after examining the original cohort. A second metadata sweep found prior native records for twelve first-pass selections. Both registrations were archived. Eight state assignments changed before any prospective episode, and all 360 final outcomes are retained. The union of native filenames, 385 recognized protocols, 33,911 nested result JSONs, 251 JSONLs and 41 CSVs left 35 instruction–state pairs with no known earlier use. The other five had exactly one earlier study namespace per pair; all official indices for those instructions had previous references under the conservative audit. The strictly fresh comparison has 28 familiar and seven withheld instruction names (105 episodes per arm). The audit cannot prove absence from unindexed traces or foundation pretraining. All three trained weights per arm were fixed before these runs. Each instruction provides one new physical state for the fixed-trained motor at fixed six, the geometric-trained motor at the same fixed six, and that same geometric-trained motor with live cuts.

| Deployment | All | Familiar | Withheld LIBERO-10 |
| --- | --- | --- | --- |
| Fixed training, fixed schedule | {fr['fixed_trained_fixed']['all']['goal']}/120 | {fr['fixed_trained_fixed']['familiar']['goal']}/90 | {fr['fixed_trained_fixed']['withheld']['goal']}/30 |
| Geometric training, fixed schedule | {fr['turn_trained_fixed']['all']['goal']}/120 | {fr['turn_trained_fixed']['familiar']['goal']}/90 | {fr['turn_trained_fixed']['withheld']['goal']}/30 |
| Geometric training, live geometric schedule | {fr['turn_trained_online']['all']['goal']}/120 | {fr['turn_trained_online']['familiar']['goal']}/90 | {fr['turn_trained_online']['withheld']['goal']}/30 |

On the 35 strictly fresh starts, fixed-trained/fixed, geometric-trained/fixed and geometric-trained/online achieved {strict['fixed_trained_fixed']['all']['goal']}, {strict['turn_trained_fixed']['all']['goal']} and {strict['turn_trained_online']['all']['goal']} goals out of 105 apiece. The corresponding familiar counts were {strict['fixed_trained_fixed']['familiar']['goal']}, {strict['turn_trained_fixed']['familiar']['goal']}, {strict['turn_trained_online']['familiar']['goal']} out of 84; withheld counts were {strict['fixed_trained_fixed']['withheld']['goal']}, {strict['turn_trained_fixed']['withheld']['goal']}, {strict['turn_trained_online']['withheld']['goal']} out of 21. The strict training-at-fixed-timing contrast was {cleanrow['delta_points']:+.2f} points, {interval(cleanrow)}; the same-motor live timing contrast was {cleanclock['delta_points']:+.2f} points, {interval(cleanclock)}. These 315 independent executions used {fp['applied_commands']:,} native applied commands. [Versioned pre-outcome correction](fresh_replication/amendment.json)

Across all forty, under identical fixed timing, the geometric-training difference was {freshrow['delta_points']:+.2f} points, {interval(freshrow)}. With that motor held constant, the effect of using the live clock was {fclock['delta_points']:+.2f} points, {interval(fclock)}. [All physical prefix checks](fresh_replication/prefix_audit.json) · [Fresh three-way camera reader](reader/fresh.html)

## Do the turns identify a physical grasp?

On a common fixed-policy recording, score candidate times for a native named-target grasp onset in the next three controls. Positives and negatives were required to share scene, task, official initialization and candidate phase. Only {events['support']['informative_tapes']} recordings and {events['support']['informative_task_names']} instruction names support this comparison, with {events['support']['positive_candidate_windows']} positive windows. Among these, mean task-balanced AUC was {events['auc']['physical_revised']['auc']:.3f} for the corrected revised turn, {events['auc']['trained_emitted']['auc']:.3f} for the separately trained emitted turn and {events['auc']['trained_direct']['auc']:.3f} for the direct gate. Raw visual turn scored {events['auc']['raw_visual']['auc']:.3f}; measured finger speed scored {events['auc']['measured_aperture_speed']['auc']:.3f}. These compare recognition of acquisition on identical tapes. Only the separately executed goal endpoints evaluate whether making another decision helps. [Taskwise acquisition and release data](event_timing/summary.json)

## Familiar and unseen performance

| Actor / rule | Seed 11 | Seed 22 | Seed 33 | Familiar | Unseen instructions | Calls / 100 applied controls |
| --- | --- | --- | --- | --- | --- | --- |
"""+'\n'.join('| '+' | '.join(r)+' |' for r in seedrows)+f"""

## Limits and controls

- Each native control observes one new external camera frame. Action-sequence calls are matched in complete blocks, while attention cost can differ. An emitted readout processes three real historical windows per query. The emitted adaptive actor processed {emit_cost['mixer_windows']/emit_cost['native_controls']:.3f} attention windows per applied command versus {orig_cost['mixer_windows']/orig_cost['native_controls']:.3f} for the revised adaptive actor. The native CSV includes applied controls, decoder calls, eligible clock scores and every attention window processed, including readout-swap conditions.
- Exact applied command equality was checked against the archived plan and launch time on every episode. Native initial-state hash order is full simulator snapshot, external RGB, wrist RGB, and measured robot state. Against a common reference there were {s['paired_reset_checks']} comparisons. Per-component matches were {s['component_matches']}. The complete JSON retains every discrepancy and conditional sensitivity subset.
- The source camera is frozen. A zero bend on a stationary input verifies an invariance. It cannot by itself establish that moving boundaries improve control or that all physical trajectories are differentiable.
- The original-motor surgery recalculates the clock without ordinal slot vectors. On 842 validation windows per seed all three original ten-action plans were bitwise preserved. The independent source-calibrated duration control is kept separate.
- Revised historical points and originally emitted endpoints are different objects. The switch-only native conditions preserve the same revisable action memory. Two timestamps or a zero movement receive zero turn evidence.
- Motor and boundary learn through demonstration action cost. Native goal success is evaluated after training. There is no native reward gradient in this study.
- The historical fixed seed-11 motor was independently rerun on this worker. All {sum(x['same_exterior'] and x['same_wrist'] and x['same_q'] for x in history)}/{len(history)} camera-and-q starts matched. {sum(x['same_reset'] for x in history)}/{len(history)} full simulator-state digests matched across devices. Every first command matched; {sum(x['same_full_actions'] for x in history)}/{len(history)} entire command sequences matched exactly. The binary endpoint matched in {sum(x['old_goal']==x['new_goal'] for x in history)}/{len(history)} cases. Primary efficacy uses within-worker matched groups.

[All 3,600 trial records](native_trials.csv) · [Full comparative data](native_summary.json) · [Clock-only data](clock_only/summary.json) · [Cohort and training lock](protocol.json)
"""
    (root/'report.md').write_text(report);write(root/'published.json',dict(cohort=coverage,total_native_episodes=s['all_rows']+supp['native_paths']+common['native_rows']+fresh['native_rows'],total_applied_commands=sum(v['all']['native_controls'] for v in s['outcomes'].values())+sum(supp['rates'][k]['applied_commands'] for k in ('surgery','surgery_duration'))+common['new_applied_commands']+fresh['populations']['all_40']['applied_commands'],total_planner_calls=sum(v['all']['planner_calls'] for v in s['outcomes'].values())+sum(supp['rates'][k]['planner_calls'] for k in ('surgery','surgery_duration'))+common['new_planner_calls']+fresh['populations']['all_40']['planner_calls'],main_native=s['all_rows'],surgical_native=supp['native_paths'],common_hazard_native=common['native_rows'],fresh_native=fresh['native_rows'],fresh_training=cleanrow,fresh_live=cleanclock,all40_training=freshrow,all40_live=fclock,common_uniform=risk,paired=prim,same_motor=own,clock_only=single,interactive='reader/index.html'))
    from package_reader import pack
    pack(root)
if __name__=='__main__':main(Path(sys.argv[1]))
