"""Summarize prospective geometry studies on the released motor from complete paired waves."""
import json


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def native_studies(study):
    experiments = [
        ('foundation_clock', 'Motor imitation cost', 'Long-horizon'),
        ('foundation_outcomes', 'Terminal return', 'Long-horizon'),
        ('unseen_instructions', 'Motor imitation cost', 'New LIBERO-90'),
        ('full_transfer', 'Motor imitation cost', 'Other LIBERO-90'),
        ('predictive_token', 'Plan-conditioned token', 'Long-horizon'),
    ]
    for folder, target, cohort in experiments:
        result = read(study/folder/'outcomes.json')
        if result.get('complete_starts') and result.get('arms'):
            yield target, cohort, result


def paper_section(study, table):
    pieces = []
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
        receipt=read(study/'foundation_outcomes/observation_audit_addendum.json')
        if receipt:
            pieces.append('During collection two independent renderers occasionally produced different wrist-camera pixels on a common control where the motor was never queried. The audit amendment retains and logs these differences, requires byte-identical external camera and measured-state histories throughout the prefix, and requires an identical wrist image at every motor query and at the actual fork. The actuator commands, full fork physics fingerprint, all task assignments and paired outcomes remain checked. The evidence packet contains the dated amendment.')
        for key,name in [('gate_heldout','source-motor instructions withheld from gate fitting'),('motor_known_long','the long-horizon instructions')]:
            r=outcomes[key]
            arms=r['arms']
            pieces.append(f'On {r["n"]} paired starts from {name}, {r["early_only"]} succeeded only under the early cut and {r["late_only"]} only under the late cut. The geometric and direct utility-trained selectors chose successful futures on {arms["geometry_utility"]["success"]} and {arms["free_utility"]["success"]} starts. The best of the two observed futures succeeded on {arms["oracle"]["success"]}.')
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
        native=read(study/'foundation_scale/native_scaling.json')
        if native:
            rr=[]
            for suite,v in native.items():
                arms=v['totals'];d=v['interaction'];lo,hi=d['task_95']
                rr.append([suite,v['paired_starts'],*[arms[k][0] for k in ('small_geometry','large_geometry','small_free','large_free','small_fixed8')],f'{100*lo:+.0f} to {100*hi:+.0f}'])
            pieces.append(table(['Test','Starts','Turn 1x','Turn 8x','Direct 1x','Direct 8x','Fixed','Interaction (pp)'],rr))
            pieces.append('The interaction subtracts the change in direct-gate success from the change in turn-based success when adding data. Fixed-eight trajectories were verified identical across model sizes.')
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

    return (summary+'<h3>What happens after training the clock for this motor?</h3><p>The robot receives two fresh π0.5 plans per complete 16 steps. The first study trains on which cut best reproduces expert controls. The second trains on which cut leads to a completed task. The fresh instruction test reuses the first study’s weights unchanged.</p><div class="rows"><table><thead><tr><th>Training signal</th><th>Test set</th><th>Learned turns</th><th>Direct gate</th><th>Fixed eight</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')
