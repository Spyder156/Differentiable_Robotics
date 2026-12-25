"""Report how active the trained clocks are and how the prespecified controls behave."""
import json
import numpy as np


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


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
    return parts
