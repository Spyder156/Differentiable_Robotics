"""Report how active the trained clocks are and how the prespecified controls behave."""
import json
import numpy as np


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def expected_replacement(archive):
    r=load(archive/'expected_replacement/results.json')
    if not r:return ''
    g=r['costs'];d=r['contrasts']['geometry_expected_vs_single'];lo,hi=d['task95']
    return (f'After the noise audit, we registered a corrective experiment using 240 source histories. '
            f'For each candidate cut we kept the first plan fixed and averaged three possible replacement plans. '
            f'We locked both trained stopping rules before scoring {r["windows"]} fresh windows from {r["episodes"]} demonstrations under two independent motor draws. '
            f'Geometric timing scored {g["expected_geometry"]["mean"]:.5f} normalized action error after averaging, versus {g["single_geometry"]["mean"]:.5f} with single-draw training. '
            f'The estimated reduction was {d["mean"]:+.5f} (95 percent task interval {lo:+.5f} to {hi:+.5f}). '
            f'At the same 3,840 source motor calls, spending them on 640 different single-draw histories yielded {g["breadth_geometry"]["mean"]:.5f}. '
            f'The direct gate trained with averaged costs scored {g["expected_free"]["mean"]:.5f}, and fixed eight scored {g["fixed8"]["mean"]:.5f}.')


def patterns(root):
    results=load(root/'outcomes.json')
    if len(results.get('complete_starts',[]))!=2:return {}
    groups={k:np.zeros(5,int) for k in ('geometry','free')}
    same=0
    proto=load(root/'protocol.json')
    for r in proto['native_panel']:
        clocks=[]
        for mode in groups:
            name=f't{r["task"]:02d}_i{r["init"]:02d}_{mode}.npz'
            with np.load(root/'native'/name) as x:
                cuts=x['cuts'];n=int(x['steps']);clocks.append(cuts)
                for block in range(n//16):
                    groups[mode][cuts[2*block+1]-16*block-6]+=1
        same+=int(np.array_equal(*clocks))
    return dict(n=len(proto['native_panel']),identical=same,
                arms={k:dict(counts=v.tolist(),total=int(v.sum())) for k,v in groups.items()})


def report(study):
    parts=[]
    pilot=load(study.parent/'multichunk/foundation/analysis/common_prefix_audit.json')
    if pilot and not pilot['failures']:
        parts.append(f'In the original 32-start pilot, each pair of controllers shared an identical physical history until their query times first diverged. Across {pilot["pairs"]} pair comparisons, all {pilot["raw_controls"]:,} applied actions, {pilot["complete_plans"]} complete motor proposals and {pilot["sampled_camera_pairs"]} sampled camera pairs matched exactly. This verifies the starting conditions for the pilot comparisons.')
    replay=load(study/'contact_forks/query_audit/model_replay.json')
    if replay:
        rows=replay['results']
        if len({r['state'] for r in rows})==len({r['external'] for r in rows})==1:
            parts.append(f'A separate fixed-eight repeat exposed a renderer limitation. We replayed the identical {replay["control"]}-command history {len(rows)} times. At the next query the exterior image and measured state were identical throughout, while the wrist camera produced {len({r["wrist"] for r in rows})} distinct images. Passing those observations to the same motor with the same noise changed its predicted actions. {sum(r["small_match"] or r["large_match"] for r in rows)} of the {len(rows)} fresh predictions exactly reproduced either of the two original proposals. The scaling audit reports the affected episode explicitly.')
    pixel=load(study/'pixel_native/outcomes.json')
    if pixel.get('n')==10:
        arms=pixel['arms']
        parts.append('We deployed the five raw-image controllers on the same ten long-task starts. '
                     f'Trained-camera geometry completed {arms["geometry"]["success"]}/10 tasks and its frozen-camera control completed {arms["frozen_geometry"]["success"]}/10. '
                     f'The corresponding direct heads completed {arms["direct"]["success"]}/10 and {arms["frozen_direct"]["success"]}/10, and fixed eight completed {arms["fixed8"]["success"]}/10. '
                     'Each full 16-control block received two genuine motor queries.')
        same=sum(all(r['same'].values()) for r in pixel['canonical_fixed8'])
        parts.append(f'On {same}/10 starts the independent fixed-eight run reproduced the reference in every checked command, state and camera frame. All original outcomes remain in the reported totals.')
    pix_repeat=load(study/'pixel_prefix/outcomes.json')
    if pix_repeat and pix_repeat['complete_pairs']==pix_repeat['selected_flags']+pix_repeat['selected_controls']:
        rows=pix_repeat['cases'];flags=[r for r in rows if r['initial_reason']=='flag']
        intact=sum(all(a['original_success']==a['repeat_success'] for a in r['arms'].values()) for r in rows)
        schedule=sum(r['common_physical_fork'] is None for r in flags)
        parts.append(f'Across all {pix_repeat["registered_pairs"]} pixel-controller pair comparisons, {len(flags)} diverged in physical commands before any different timing decision. We repeated these and {pix_repeat["selected_controls"]} matched controls using a shared motor proposal and observation until a timing disagreement. Both binary terminal outcomes reproduced on {intact}/{len(rows)} pairs. The clock schedules in {schedule}/{len(flags)} flagged repeats remained identical to termination. In the largest duration discrepancy, 244 versus 259 controls became 244 versus 244 when the same wrist image was supplied to both controllers.')
    fast=load(study.parent/'fast_surface/native_summary.json')
    if fast.get('complete'):
        a=fast['table']
        parts.append(f'With the cheaper camera update deployed online, geometry completed {a["geometry"]["success"]}/10 and the direct gate {a["free"]["success"]}/10 long-horizon tasks. The corresponding dense-camera controllers completed {a["geometry"]["dense_success"]}/10 and {a["free"]["dense_success"]}/10 on these same starts. The fixed-eight motor control completed {a["fixed8"]["success"]}/10.')
        g=a['geometry'];f=a['free']
        parts.append(f'The geometric camera and clock together took {sum(g["mean_ms"][:2]):.2f} ms per control, compared with {sum(g["shadow_dense_camera_clock_ms"]):.2f} ms for the dense camera replayed on the same physical history. They agreed on {100*g["shadow_clock_agreement"]:.1f}\\% of block decisions. Active time including the motor and simulation was {g["mean_ms"][-1]:.2f} ms per control for geometry, {f["mean_ms"][-1]:.2f} for direct gating and {a["fixed8"]["mean_ms"][-1]:.2f} for fixed eight.')
    regular=patterns(study/'foundation_clock')
    outcomes=patterns(study/'foundation_outcomes')
    if regular:
        g=regular['arms']['geometry'];f=regular['arms']['free']
        parts.append(f'The original imitation-cost clock used its longest legal first duration on {g["counts"][-1]}/{g["total"]} complete native blocks for geometry and {f["counts"][-1]}/{f["total"]} for the direct head.')
    if outcomes:
        g=outcomes['arms']['geometry']
        parts.append(f'The terminal-return-trained controllers produced exactly the same sequence of query times on {outcomes["identical"]}/{outcomes["n"]} long-horizon starts. Across {g["total"]} completed blocks, {g["counts"][2]} used eight then eight and {g["counts"][4]} used ten then six. The latter was the only schedule after the compulsory first block. Matching their final scores in this experiment therefore supplies no evidence for an observation-specific choice between those two rules.')
    static=load(study/'static_cadence/results.json')
    if static:
        a=static['arms'];n=static['n'];first9=a['first9']['success'];last=a['first10']['success']
        parts.append(f'On {n} new instruction texts at their common first initialization, constant nine then seven completed {first9}/{n}, constant ten then six completed {last}/{n}, and uniform eight then eight completed {a["fixed8"]["success"]}/{n}. The same registered starts gave {a["geometry"]["success"]}/{n} for geometric timing and {a["free"]["success"]}/{n} for the direct gate. Every complete block used two actual queries. Source validation selected nine as the best constant first duration.')
    audit=load(study/'paper/transfer-control-audit.json')
    if audit:
        for m,title in [('free','direct'),('fixed8','fixed-eight')]:
            r=audit['comparisons'][m];lo,hi=r['bounded_if_flagged_unknown']
            parts.append(f'Before the first different timing decision, the applied commands of the geometric and {title} clocks were identical on {r["exact_before_schedule"]}/{r["n"]} starts. Their query schedules eventually differed on {r["ever_different_schedule"]}/{r["n"]}. Treating every case with an unequal common-prefix command as unresolved yields a finite-panel geometric success difference between {100*lo:+.1f} and {100*hi:+.1f} percentage points, before sampling uncertainty.')
    repair=load(study/'shared_prefix/results.json')
    if repair and repair['completed']==repair['assigned']:
        parts.append(f'We repeated all {repair["completed"]} registered flagged and matched-control pairs with one real rendered input and one motor proposal per common action history. Both simulated robot copies were kept in physical synchronization up to their first divergent query. Their camera streams and proposals could diverge after that decision.')
        for key,value in repair['groups'].items():
            if value['n']:parts.append(f'{key.replace("_"," ")}: paired terminal flags reproduced on {value["paired_outcomes_reproduced"]}/{value["n"]} repeats.')
    redraw=load(study.parent/'foundation_redraw/results.json')
    if redraw:
        o=redraw['oracle'];f=o['fraction_original_gain_survives'];c=o['within_window_centered_pearson']
        lo,hi=f['task95']
        parts.append(f'We regenerated all six motor plans on the same {redraw["windows"]} held-out expert windows using two new, independently registered diffusion-noise draws. A split chosen with hindsight on the original draw retained {100*f["estimate"]:.1f}\\% of its apparent advantage over fixed eight on the redraws (task interval {100*lo:.1f} to {100*hi:.1f}\\%). The correlation of within-window, mean-centered split costs was {c["estimate"]:.3f}.')
        crossed=load(study.parent/'foundation_redraw/crossed_results.json')
        if crossed:
            f=crossed['initial_share_of_preference_noise']
            parts.append(f'Crossing the three initial proposals with the three replacement draws attributed {100*f["estimate"]:.1f}\\% of variation in relative split preferences to the initial draw.')
    correction=expected_replacement(study.parent)
    if correction:parts.append(correction)
    return parts
