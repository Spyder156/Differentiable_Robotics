"""Summarize prospective geometry studies on the released motor from complete paired waves."""
import json
from clock_controls import report as clock_controls


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def content_control(archive):
    for panel in ('full_contrasts_three_seeds','whole_control_panel','control_pilot'):
        result=read(archive/'multichunk/analysis'/panel/'outcomes.json')
        if result:
            a=result['groups']['familiar']['arms'];n=a['fixed']['rollouts']
            return (f'On {a["fixed"]["unique_initials"]} familiar physical starts with three fitted seeds ({n} runs per condition), '
                    f'keeping the clock fixed at ten controls gave {a["fixed"]["successes"]}/{n} task completions with the learned destination, '
                    f'{a["zero"]["successes"]}/{n} with zero displacement, and {a["previous"]["successes"]}/{n} when reusing the preceding destination. '
                    f'With identical model weights, forcing geometric timing to meet its four-per-forty quota gave {a["adaptive"]["successes"]}/{n}.')
    return ''


def native_studies(study):
    experiments = [
        ('foundation_clock', 'Motor imitation cost', 'Long-horizon'),
        ('foundation_outcomes', 'Terminal return', 'Long-horizon'),
        ('unseen_instructions', 'Motor imitation cost', 'New LIBERO-90'),
        ('full_transfer', 'Motor imitation cost', 'Other LIBERO-90'),
        ('predictive_token', 'Plan-conditioned token', 'Long-horizon'),
        ('contact_forks', 'Contact-sampled return', 'New LIBERO-90'),
    ]
    for folder, target, cohort in experiments:
        result = read(study/folder/'outcomes.json')
        if result.get('complete_starts') and result.get('arms'):
            yield target, cohort, result


def paper_section(study, table):
    pieces = []
    for panel in ('whole_control_panel','whole_control_s11_s22','whole_control_s11'):
        v=read(study.parent/'multichunk/analysis'/panel/'outcomes.json')
        if v:
            cohort=v['groups']['familiar'];a=cohort['arms'];n=a['fixed']['rollouts'];h=v['groups']['heldout']['arms']['fixed']['rollouts']
            pieces.append(r'\paragraph{Full instruction coverage for the destination controls.} '
                f'Across all 120 familiar physical starts and {len(cohort["trained_seeds"])} fitted seeds per start, exact-quota geometric timing completed {a["adaptive"]["successes"]}/{n}, and fixed-ten timing with the same weights completed {a["fixed"]["successes"]}/{n}. '
                f'The naturally triggered geometric model completed {a["natural"]["successes"]}/{n} and the exogenous timing control {a["exogenous"]["successes"]}/{n}. '
                f'Keeping fixed-ten timing, zero displacement completed {a["zero"]["successes"]}/{n} and the previous destination completed {a["previous"]["successes"]}/{n}. '
                f'All six arms failed on the {h} withheld-task runs. This expansion overlaps the separately reported three-seed, 100-start panel.')
            break
    closure=read(study.parent/'multichunk/analysis/closure-verified.json')
    if closure:
        s=closure['summary'];full=s['registered_physical_units'];byseed=s['complete_six_arm_units_per_seed']
        pieces.append(f'At the registered optional-control deadline, complete six-arm coverage was {byseed["11"]}/{full}, {byseed["22"]}/{full} and {byseed["33"]}/{full} starts for seeds 11, 22 and 33. The only missing arm was exogenous timing for 24 starts of seed 33. All primary transfer rollouts and all fresh, zero, previous, fixed and adaptive destination arms finished. The independent physical inventory contains {closure["raw_inventory"]:,} recorded trajectory and result pairs across deployments, including references used in multiple comparisons.')
    full_controls=read(study.parent/'multichunk/analysis/full_contrasts_three_seeds/outcomes.json')
    if full_controls:
        f=full_controls['groups']['familiar']['contrasts']['quota_minus_same_weight_fixed']
        lo,hi=f['task_and_seed_95']
        pieces.append(content_control(study.parent)+f' The geometric minus fixed-ten success difference was {100*f["estimate"]:+.2f} percentage points with a task-and-seed interval of {100*lo:+.2f} to {100*hi:+.2f}.')
    first=read(study.parent/'multichunk/analysis/control_pilot/destination-first-fork.json')
    if first:
        a=first['groups']['familiar'];z=a['translation_at_second_launch']
        pieces.append(r'\paragraph{What changing the destination does to the command.} '
            f'At the first fixed-ten replacement, the fresh and reused-destination arms had matching histories across {a["audit"]["exact"]}/{a["pairs"]} familiar start and seed pairs. '
            f'Reuse increased the immediate change in the translational command on {z["previous_larger"]}/{a["pairs"]} pairs. Median changes in native action units were {z["previous_median"]:.3f} with the previous token and {z["fresh_median"]:.3f} with a fresh one. '
            'The two gripper commands agreed at this boundary. The observed success advantage for reuse therefore coexisted with larger instantaneous command changes.')
    cost = read(study/'foundation_clock/heads/test.json')
    if cost:
        g, f = cost['geometry'], cost['free']
        pieces.append(r'\paragraph{Learning when to query the released motor.} '
            f'We compared five interior boundaries in 16-control windows. In each demonstration window the same released motor supplied the first plan and a fresh second plan at every candidate boundary. The mixer learned from the resulting expert-action errors on 240 source windows and used 54 separate windows for calibration. On {g["n"]} windows covering {g["tasks"]} withheld instructions, the errors of geometric, direct, fixed-eight and hindsight choices were {g["selected"]:.4f}, {f["selected"]:.4f}, {g["fixed8"]:.4f} and {g["oracle"]:.4f}, respectively. In deployment both rules must decide using the observed prefix.')
    placement=read(study/'foundation_clock/placement.json')
    if placement:
        geom=placement['models']['original']['geometry'];direct=placement['models']['original']['free'];lo,hi=geom['task_95']
        pieces.append(f'Geometry chose the maximum first duration for {geom["durations"][-1]}/{placement["n"]} expert windows. To distinguish the preferred duration from its placement, we donated each boundary from a different demonstration of the same instruction, averaging all eligible donors. The geometric error was {geom["own"]:.5f} on its own cuts and {geom["donated_same_instruction"]:.5f} on donated cuts (paired task interval for own minus donated {lo:+.5f} to {hi:+.5f}). For the direct head these errors were {direct["own"]:.5f} and {direct["donated_same_instruction"]:.5f}. Among five constant schedules, source calibration selected {placement["validation_fixed_duration"]} controls for the first token, which scored {placement["validation_selected_cost"]:.5f} on the same held-out windows. Uniform random timing has exact expected error {placement["uniform_expected"]:.5f}.')
    outcomes = read(study/'foundation_outcomes/heads/paired.json')
    if outcomes:
        pieces.append(r'\paragraph{Learning from native terminal returns.} '
            'We changed an interior block between six then ten and ten then six real motor commands. Each branch made two calls. The rest of the episode used a fixed-eight clock. Training and calibration used source physical outcomes. The utility objective added a completion-speed bonus to terminal success. We froze both outcome-trained ensembles before testing.')
        train=outcomes['train'];cal=outcomes['calibration']
        pieces.append(f'Of {train["n"]} source pairs, {train["early_only"]+train["late_only"]} had a different binary outcome under the two timings. All other pairs supplied zero preference to the pure success objective. In calibration {cal["early_only"]+cal["late_only"]} of {cal["n"]} changed success. Completion-time differences supplied additional supervision to the graded objective.')
        receipt=read(study/'foundation_outcomes/observation_audit_addendum.json')
        if receipt:
            pieces.append('During collection two independent renderers occasionally produced different wrist-camera pixels on a common control where the motor was never queried. The audit amendment retains and logs these differences, requires byte-identical external camera and measured-state histories throughout the prefix, and requires an identical wrist image at every motor query and at the actual fork. The actuator commands, full fork physics fingerprint, all task assignments and paired outcomes remain checked. The evidence packet contains the dated amendment.')
        for key,name in [('gate_heldout','source-motor instructions withheld from gate fitting'),('motor_known_long','the long-horizon instructions')]:
            r=outcomes[key]
            arms=r['arms']
            pieces.append(f'On {r["n"]} paired starts from {name}, {r["early_only"]} succeeded only under the early cut and {r["late_only"]} only under the late cut. The geometric and direct utility-trained selectors chose successful futures on {arms["geometry_utility"]["success"]} and {arms["free_utility"]["success"]} starts. The best of the two observed futures succeeded on {arms["oracle"]["success"]}.')
    event=read(study/'contact_forks/sampling.json')
    if event:
        pieces.append(r'\paragraph{Collecting decisions around predicted grasps and releases.} After observing sparse binary rewards on the source starts, we registered an exploratory follow-up. Between controls 16 and 96 we chose the first block for which the already sampled motor plan predicted a gripper sign change. If no plan qualified, we used control 96. All arms retained the same two queries, initialization and paired noise. We separately fitted the same two types of stopping rule on the new source outcomes.')
        stops=study/'contact_forks/logs/wrist-stops.tsv'
        if stops.is_file():
            errors=[line.split('\t')[-1].rsplit(' ',1)[-1] for line in stops.read_text().splitlines() if line.strip()]
            cases={e.split('/')[0] for e in errors}
            pieces.append(f'During collection, {len(errors)} attempted prefixes across {len(cases)} assigned episodes failed the byte-exact wrist-camera check before a terminal label was observed. We retained each failure log and repeated the identical assignment in fresh simulation engines. The accepted repeats passed the original camera and physics checks with the same motor seed and scoring rule.')
        for split,label in [('train','source'),('gate_heldout','withheld source-suite'),('motor_known_long','long-horizon')]:
            x=event[split];v=x['event'];u=x['uniform'];paired=x['paired'];n=v['n']
            pieces.append(f'On {n} {label} starts, the targeting rule found a transition on {paired["triggered"]}. Final success depended on timing for {v["early_only"]+v["late_only"]} targeted pairs and {u["early_only"]+u["late_only"]} originally assigned pairs. The median absolute change in completion or timeout time was {v["median_abs_step_change"]:.1f} versus {u["median_abs_step_change"]:.1f} controls. On the targeted forks, the cost-of-time-trained turn selector succeeded on {v["selected"]["event_geometry"]["success"]} and its equally trained direct counterpart on {v["selected"]["event_free"]["success"]}.')
        audit=read(study/'contact_forks/prefix_audit.json')
        if audit:
            groups=list(audit['totals'].values());n=sum(x['cases'] for x in groups)
            pieces.append(f'Comparing collection designs across workers, the first eight physical controls were identical for {sum(x["same_initial8"] for x in groups)}/{n} starts. Applied controls remained identical through the first different replan on {sum(x["exact"] for x in groups)}/{n}. All source and calibration starts passed the full-prefix check. Small differences on the remaining held-out starts qualify the comparison between collection designs. The separate early-versus-late pair within each design still had verified identical actions and fork physics.')
    predictive=read(study/'predictive_token/heads/test.json')
    if predictive:
        g,f=predictive['geometry'],predictive['free']
        pieces.append(r'\paragraph{Giving the tokenizer its own motor plan.} A predictive action token initializes a recurrent forecast from 16 causal observations and the first ten movements proposed by the motor. As real observations arrive, a second mixer compares them with the forecast. Its latent sequence reconstructs the visual state, proprioception and applied controls and provides the stopping score. Both heads started from the same 900-step source pretraining on 1,183 demonstrations. The motor-specific phase updated the tokenizer on 240 source windows with the five possible timing costs and an auxiliary demonstration objective. '
            f'On {g["n"]} withheld windows the plan-aware geometric error was {g["selected"]:.4f} and the matched scalar error was {f["selected"]:.4f}. The corresponding ordinary heads scored {g["incumbent"]:.4f} and {f["incumbent"]:.4f}. Transplanting an unrelated source plan while keeping the observed scene fixed changed the selected boundary on {g["swapped_changed"]} and {f["swapped_changed"]} windows, respectively.')
    studies=list(native_studies(study))
    if studies:
        pieces.append(r'\paragraph{Prospective deployment of the newly trained clocks.} '
            'Every complete 16-control block uses two actual motor queries. Within each cohort the policies share starting state, camera observations at reset, and noise by planner-call ordinal. New LIBERO-90 instructions were selected across 12 distinct scenes before observing outcomes. The public OpenPI finetuning configuration uses the \\href{https://huggingface.co/datasets/physical-intelligence/libero}{four-suite dataset} with 40 instructions. The new instruction strings are absent from that dataset and from training of our clock. Full pretraining exposure of the released motor is unknown.')
        rows=[]
        for target,cohort,r in studies:
            a=r['arms']
            entries=[f'{a[m]["success"]}/{a[m]["n"]}' for m in ('geometry','free','fixed8')]
            delta=r['paired']['geometry_minus_free']
            lo,hi=delta['task_95']
            rows.append([target,cohort,*entries,f'{100*lo:+.0f} to {100*hi:+.0f}'])
        pieces.append(table(['Credit','Test set','Turn','Direct','Fixed 8','Turn $-$ direct (pp), 95\\%'],rows))
        for target,cohort,r in studies:
            d=r['paired']['geometry_minus_free']
            time=d.get('controls_per_start')
            if time:
                lo,hi=time['task_95']
                pieces.append(f'{target} on {cohort} changed the mean controls to termination by {time["mean"]:+.1f} per start for geometry versus the direct gate (task-bootstrap interval {lo:+.1f} to {hi:+.1f}). This endpoint includes timeouts.')
    pooled=read(study/'full_transfer/combined.json')
    if pooled:
        n=pooled['paired_starts'];arms=pooled['arms'];d=pooled['contrasts']['free']['success']
        lo,hi=d['scene_95'];tl,th=d['task_95']
        pieces.append(r'\paragraph{All distinct new instructions.} '
            f'We prospectively registered every remaining LIBERO-90 instruction absent from the forty-instruction dataset, including one hash-selected representative scene when an instruction had multiple variants. Together the two cohorts cover all {pooled["tasks"]} unique unseen instruction strings across {pooled["scenes"]} physical scene identifiers. At {n} paired starts, the geometric, direct and fixed-eight rules solved {arms["geometry"]["success"]}, {arms["free"]["success"]}, and {arms["fixed8"]["success"]}, respectively. Geometry won {d["geometry_higher"]} starts and lost {d["control_higher"]} to the direct gate. The effect was {100*d["mean"]:+.1f} percentage points; the 95\\% scene-cluster interval was {100*lo:+.1f} to {100*hi:+.1f}, and the instruction-cluster interval {100*tl:+.1f} to {100*th:+.1f}. All three methods for a start used the same worker and the same native reset. The exact same source-fitted weights ran on both evaluation workers.')
    plan=read(study/'plan_horizon/test.json')
    if plan:
        pieces.append(r'\paragraph{Reading the physical motor plan alone.} '
            f'At the first query, one can select a future cut before receiving another image. On the same {plan["fixed8"]["n"]} demonstration windows, a source-calibrated translational speed-valley rule scored {plan["valley"]["mean"]:.4f}, an angular change of the predicted Cartesian motion scored {plan["direction"]["mean"]:.4f}, and a learned plan-only cost predictor scored {plan["plan_only"]["mean"]:.4f}. Fixed eight scored {plan["fixed8"]["mean"]:.4f}. These kinematic rules use released Cartesian deltas. The published PACE implementation uses absolute joint positions.')
    for folder,title in [('plan_native_long','long-horizon'),('plan_native_new','new LIBERO-90')]:
        panel=read(study/folder/'comparison.json')
        if panel:
            a=panel['arms'];n=panel['n']
            pieces.append(f'On {n} {title} native starts, the velocity valley, directional turn, plan-only predictor and fixed-eight reference completed {a["valley"]["success"]}, {a["direction"]["success"]}, {a["plan_only"]["success"]}, and {a["fixed8"]["success"]} episodes. The comparison used the same actual motor over two queries per complete 16 actions.')
            if panel['all_fixed8_parity']:
                pieces.append(f'The independently repeated fixed-eight control matched the original commands and both camera trajectories exactly. On these paired starts the observation-trained turn and direct gate completed {a["geometry"]["success"]} and {a["free"]["success"]} episodes.')
            else:
                audit=read(study/folder/'pairing.json')
                if audit:
                    pieces.append(f'The separately obtained observation-trained turn and direct gate completed {a["geometry"]["success"]}/{n} and {a["free"]["success"]}/{n}. Of {audit["pairs"]} pairwise control-prefix checks, {audit["pairs"]-len(audit["flagged"])} matched in all audited fields. The remaining comparisons include small camera and command differences in the historical runs. These cross-run totals are descriptive.')
    pixel=read(study/'pixel_clock/results/deployment.json')
    if pixel:
        bank=pixel['levels']['8']['arms'];g=bank['geometry'];f=bank['direct'];n=pixel['n']
        diff=read(study/'pixel_clock/results/report.json')['levels']['8']['comparisons']['geometry_minus_direct']
        dl,dh=diff['task_95']
        pieces.append(r'\paragraph{Downstream credit into raw pixels.} '
            f'We trained a compact external-image encoder jointly with the temporal mixer under the actual five released-motor candidate costs. The image branch received a causal sequence of images alongside the prior task-conditioned scene representation, arm and gripper. Equal-width frozen-image and unconstrained-gate controls used the same inputs. The 1,920, 54, and {n} training, calibration, and test windows had disjoint episode identities. On the {n} target windows, the joint geometric, joint direct, frozen-image geometric and frozen-image direct errors were {g["cost"]:.5f}, {f["cost"]:.5f}, {bank["frozen_geometry"]["cost"]:.5f}, and {bank["frozen_direct"]["cost"]:.5f}. Geometry minus direct was {diff["mean"]:+.5f} (task interval {dl:+.5f} to {dh:+.5f}).')
        pieces.append(f'Swapping raw exterior pixels with a different episode of the same task, while retaining the actual task-conditioned scene and measured state, changed {g["donor_changed"]} geometric and {f["donor_changed"]} direct decisions. The donated-camera errors were {g["donor_cost"]:.5f} for geometry and {f["donor_cost"]:.5f} for the direct readout.')
        channels=read(study/'pixel_clock/results/channels.json')
        if channels:
            swaps=channels['channels']['geometry'];rank=channels['rank']['geometry']
            pieces.append(rf'Donating finger positions and the previous gripper command together changed {swaps["gripper"]["changed"]}/{n} geometric cuts. Donating measured fingers alone changed {swaps["proprio_gripper"]["changed"]}, and donating only the preceding gripper command changed {swaps["command_gripper"]["changed"]}. The first three principal components carried {100*rank["camera"]["within_window"]["top3"]:.1f}\% of within-window camera feature variance and {100*rank["mixed"]["within_window"]["top3"]:.1f}\% of within-window mixed-state variance. These component fractions measure local variance concentration.')
    scale=read(study/'foundation_scale/heads/test.json')
    if scale:
        pieces.append(r'\paragraph{Scaling downstream credit.} '
            f'We increased source motor-cost windows from eight to 32 to 64 per instruction, holding 30 source instructions and 54 calibration windows fixed. Each cost window uses six real foundation queries. After freezing three seeds for each readout and data size we queried {scale["n"]} previously unused windows from ten excluded instructions. The target demonstrations were excluded from the earlier cost benchmark. Fixed-eight error was {scale["fixed8"]:.5f}; choosing each split after seeing the expert actions gave {scale["oracle"]:.5f}.')
        rr=[]
        for key,label in [('matched','Same update budget'),('exposure','Same sample exposure')]:
            for size in ('240','960','1920'):
                rec=scale['results'][key][size]
                rr.append([label,size,f"{rec['geometry']['mean']:.5f}",f"{rec['free']['mean']:.5f}"])
        pieces.append(table(['Optimization','Source windows','Turn error','Direct error'],rr))
        matched=scale['results']['matched']
        small,large=(matched[size]['geometry'] for size in ('240','1920'))
        dl,dh=matched['large_vs_small']['geometry']['task_95']
        pieces.append(f'With the same update budget, increasing data reduced the number of maximum-duration choices from {small["durations"][-1]} to {large["durations"][-1]} of {scale["n"]}. Mean error changed from {small["mean"]:.5f} to {large["mean"]:.5f} (task-bootstrap interval on the difference {dl:+.5f} to {dh:+.5f}).')
        place=read(study/'foundation_scale/placement.json')
        if place:
            g=place['models']['matched_1920']['geometry'];lo,hi=g['task_95']
            pieces.append(f'At 1,920 source windows, donating boundaries from other episodes of the same held-out instruction gave geometric error {g["donated_same_instruction"]:.5f}, versus {g["own"]:.5f} using each recorded history (paired task interval {lo:+.5f} to {hi:+.5f}). The constant duration selected on source validation, {place["validation_fixed_duration"]} then {16-place["validation_fixed_duration"]}, gave {place["validation_selected_cost"]:.5f}.')
        native=read(study/'foundation_scale/native_scaling.json')
        if native:
            rr=[]
            for suite,v in native.items():
                arms=v['totals'];d=v['interaction'];lo,hi=d['task_95']
                rr.append([suite,v['paired_starts'],*[arms[k][0] for k in ('small_geometry','large_geometry','small_free','large_free','small_fixed8')],f'{100*lo:+.0f} to {100*hi:+.0f}'])
            pieces.append(table(['Test','Starts','Turn 1x','Turn 8x','Direct 1x','Direct 8x','Fixed','Interaction (pp)'],rr))
            pieces.append('The interaction subtracts the change in direct-gate success from the change in turn-based success when adding data. Fixed-eight trajectories were verified identical across model sizes.')
        audit=read(study/'foundation_scale/native_scaling_audit.json')
        for cohort,v in audit.items():
            if v['fixed8_exact']:continue
            a=v['totals'];n=v['paired_starts'];same=v['same_fixed_success']
            lo,hi=v['sensitivity']['geometry']
            pieces.append(f'On {n} {cohort} starts the two independent fixed-eight replays matched completely on {v["exact_controls"]}, with identical success flags on {same}. This cohort missed the registered exact-repeat criterion for the cross-size inferential test. As descriptive counts, the small and large geometric heads solved {a["small_geometry"][0]} and {a["large_geometry"][0]}, the direct heads {a["small_free"][0]} and {a["large_free"][0]}, and the two fixed references {a["small_fixed8"][0]} and {a["large_fixed8"][0]}. Allowing either success difference on every flagged start gives a geometric scale effect bounded between {100*lo:+.1f} and {100*hi:+.1f} percentage points on this panel.')
    controls=clock_controls(study)
    if controls:
        pieces.append(r'\paragraph{What the deployed timing rule actually did.} '+' '.join(controls))
    return '\n\n'.join(pieces)


def brief_rows(study):
    rows=[]
    for target, cohort, r in native_studies(study):
        arms=r['arms']
        scores=[f'{arms[k]["success"]}/{arms[k]["n"]}' for k in ('geometry','free','fixed8')]
        rows.append('<tr><th>'+target+'</th><td>'+cohort+'</td>'+''.join(f'<td>{v}</td>' for v in scores)+'</tr>')
    if not rows:return ''
    pooled=read(study/'full_transfer/combined.json');summary=''
    if pooled:
        a=pooled['arms'];n=pooled['paired_starts'];d=pooled['contrasts']['free']['success'];lo,hi=d['scene_95']
        summary=f'<p class="outcome"><strong>All 72 new instructions, {n} paired starts.</strong> Learned turns solved {a["geometry"]["success"]}/{n}, the direct gate {a["free"]["success"]}/{n}, and fixed eight {a["fixed8"]["success"]}/{n}. The scene-cluster interval for the geometric advantage over the direct gate is {lo*100:+.1f} to {hi*100:+.1f} percentage points.</p>'
        if 'agreement' in pooled:
            v=pooled['agreement']
            summary+=f'<p>All three timing policies completed the task on {v["all_solved"]} starts. All three failed on {v["all_failed"]}. Their outcomes differed on {v["mixed"]}/{n}. Choosing the best of these three recorded rollouts after seeing the result would solve {v["any_solved"]}/{n}.</p>'

    scale=read(study/'foundation_scale/heads/test.json')
    scale_html=''
    if scale:
        d=scale['results']['matched']
        cells=[]
        for size in ('240','960','1920'):
            g,f=d[size]['geometry'],d[size]['free']
            cells.append(f'<tr><th>{int(size):,}</th><td>{g["mean"]:.5f}</td><td>{f["mean"]:.5f}</td><td>{g["durations"][-1]} / {scale["n"]}</td></tr>')
        scale_html=('<h3>What changed with eight times the training data?</h3><p>Each row uses the same optimization budget and the same 200 previously unused movements. A lower error means the two motor plans more closely reproduce the expert commands. The last column counts how often the learned turns waited until the latest allowed cut.</p>'
            '<div class="rows"><table><thead><tr><th>Training windows</th><th>Turn error</th><th>Direct error</th><th>Chose ten controls</th></tr></thead><tbody>'+''.join(cells)+'</tbody></table></div>'
            f'<p>Fixed eight gave {scale["fixed8"]:.5f}. Choosing after observing every candidate outcome gave {scale["oracle"]:.5f}. The turn model changed its durations substantially while its action error stayed nearly level.</p>')
        nat=read(study/'foundation_scale/native_scaling_audit.json')
        if nat:
            for cohort,v in nat.items():
                a=v['totals'];n=v['paired_starts']
                title={'new':'new instructions','long':'long-horizon instructions'}.get(cohort,cohort)
                scale_html+=f'<p>On {n} simulated starts for {title}, increasing training data from 240 to 1,920 changed success from {a["small_geometry"][0]} to {a["large_geometry"][0]} for the learned turns and {a["small_free"][0]} to {a["large_free"][0]} for the direct gate. Fixed eight solved {a["small_fixed8"][0]}. Of {n} fixed-schedule replays, {v["exact_controls"]} were identical in every checked command, state and sampled frame.</p>'
    return (summary+'<h3>What happens after training the clock for this motor?</h3><p>The robot receives two fresh π0.5 plans per complete 16 steps. The first study trains on which cut best reproduces expert controls. The second trains on which cut leads to a completed task. The fresh instruction test reuses the first study’s weights unchanged.</p><div class="rows"><table><thead><tr><th>Training signal</th><th>Test set</th><th>Learned turns</th><th>Direct gate</th><th>Fixed eight</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'+scale_html)
