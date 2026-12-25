"""Render the focused paper and its paired visual result from the frozen evidence."""
import json
from pathlib import Path
from clock_controls import patterns, expected_replacement
from foundation_studies import content_control
import subprocess
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def picture(study,pooled,out):
    if not pooled:return ''
    rows=sorted(pooled['rows'],key=lambda r:(r['scene'],r['instruction'],r['init']))
    pos=next((r for r in rows if r['geometry']['success']>r['free']['success']),None)
    neg=next((r for r in rows if r['geometry']['success']<r['free']['success']),None)
    cases=[r for r in (pos,neg) if r is not None]
    if not cases:cases=rows[:1]
    fig,axes=plt.subplots(len(cases),4,figsize=(7.2,2.08*len(cases)),squeeze=False)
    labels=['Common reset','Learned turn','Direct gate','Fixed eight']
    for row,axs in zip(cases,axes):
        stem=f't{row["task"]:02d}_i{row["init"]:02d}_'
        for j,(ax,mode) in enumerate(zip(axs,['geometry','geometry','free','fixed8'])):
            with np.load(study/row['worker']/'native'/(stem+mode+'.npz')) as z:
                t=0 if j==0 else -1
                ax.imshow(z['rgb'][t]);ax.set_xticks([]);ax.set_yticks([])
                if j==0:ax.set_xlabel('Start '+str(row['init']),fontsize=8)
                else:ax.set_xlabel(('Solved' if z['success'] else 'Timed out')+' · '+str(int(z['steps']))+' controls',fontsize=8)
            for spine in ax.spines.values():spine.set_visible(False)
            if row is cases[0]:ax.set_title(labels[j],fontsize=9)
        axs[0].set_ylabel('\n'.join(textwrap.wrap(row['scene'].replace('_',' '),16)),fontsize=8)
    fig.tight_layout(pad=.5)
    fig.savefig(out/'new-instruction-episodes.pdf',bbox_inches='tight')
    plt.close(fig)
    instructions=' '.join(f'Row {i+1}: {r["instruction"]}.' for i,r in enumerate(cases))
    return (r'\begin{figure}[!ht]\centering\includegraphics[width=.97\linewidth]{new-instruction-episodes.pdf}'
            r'\caption{Front-camera resets and actual terminal frames on held-out instructions. '
            +instructions+' Within each available direction of disagreement, we selected the first case by scene, instruction and start index. If every outcome agrees, the first case is shown. The interactive supplement contains both cameras for every start.}'+r'\end{figure}')


def create(archive,out):
    study=archive/'full_chunks_dec25'
    pooled=read(study/'full_transfer/combined.json')
    if pooled:
        modes=['geometry','free','fixed8'];n=pooled['paired_starts'];a=pooled['arms']
        counts=[a[m]['success'] for m in modes]
        d=pooled['contrasts']['free']['success'];lo,hi=d['scene_95'];fixed=pooled['contrasts']['fixed8']['success']
        result=(f'Across {pooled["tasks"]} new instruction texts and {n} paired simulator starts, the learned turn completed '
                f'{counts[0]}, the direct gate {counts[1]}, and fixed eight {counts[2]}. The difference between learned turns and the direct gate was '
                f'{100*d["mean"]:+.1f} percentage points (95\\% scene-cluster interval {100*lo:+.1f} to {100*hi:+.1f}).')
        if lo>0:claim='The geometric readout transferred better than its matched scalar comparator in this simulation panel.'
        elif hi<0:claim='The direct gate transferred better than the geometric readout in this simulation panel.'
        else:claim='This experiment leaves their relative transfer performance unresolved.'
        detailed=(f'The {n} paired starts covered {pooled["scenes"]} physical scenes. Learned turns won {d["geometry_higher"]} and lost '
            f'{d["control_higher"]} starts to the scalar gate. Against fixed eight the corresponding counts were '
            f'{fixed["geometry_higher"]} and {fixed["control_higher"]}. Across the same starts geometry executed '
            f'{a["geometry"]["calls"]:,} real motor queries, the direct gate {a["free"]["calls"]:,}, and fixed eight {a["fixed8"]["calls"]:,}. '
            'The local quota was exact in each complete block. Different episode durations produce different total query counts.')
        cases=picture(study,pooled,out)
        if 'agreement' in pooled:
            v=pooled['agreement']
            detailed+=(f' All three methods succeeded on {v["all_solved"]} starts and all three failed on {v["all_failed"]}. '
                       f'Only {v["mixed"]}/{n} starts had different terminal outcomes across these three timing policies. '
                       f'Even selecting the best of these three complete rollouts in hindsight gives {v["any_solved"]}/{n}. '
                       'Other timing schedules and other motor policies could change this count.')
        if 'scene_sign_sensitivity' in fixed:
            test=fixed['scene_sign_sensitivity']
            detailed+=(f' Only {test["nonzero"]} of {pooled["scenes"]} physical scenes contributed a nonzero net difference against fixed eight. '
                       f'A supplementary two-sided sign-flip check on whole-scene differences gave $p={test["two_sided_p"]:.3f}$ under a symmetric null. The registered scene-cluster bootstrap is our primary uncertainty analysis.')
        audit=read(study/'paper/transfer-control-audit.json')
        if audit and audit['comparisons']['free']['n']==n:
            g=audit['durations']['geometry'];f=audit['durations']['free']
            detailed+=(f' The learned turn waited until the final permitted cut on {g[-1]:,}/{sum(g):,} complete blocks. The direct gate did so on {f[-1]:,}/{sum(f):,}. '
                       f'Their schedules differed somewhere in {audit["comparisons"]["free"]["ever_different_schedule"]}/{n} rollouts.')
    else:
        result='We registered both starting states for all 72 distinct LIBERO-90 instruction texts excluded from the clock training.'
        claim='The full instruction-transfer panel was still accumulating at this revision.'
        detailed='The instruction-transfer table will be generated from a complete matched wave.'
        cases=''
    graded=read(study/'foundation_outcomes/heads/paired.json')
    terminal=''
    if graded:
        t=graded['train'];long=graded['motor_known_long'];g=graded['gate_heldout']
        terminal=(f'Only {t["early_only"]+t["late_only"]} of {t["n"]} source pairs supplied a preference about final success. '
            f'Moving the query changed success on {g["early_only"]+g["late_only"]}/{g["n"]} held-out source-suite starts and '
            f'{long["early_only"]+long["late_only"]}/{long["n"]} long-horizon starts. The geometry and scalar heads trained on graded return each '
            f'completed {long["arms"]["geometry_utility"]["success"]}/{long["n"]} in the long-horizon branch lookup.' if long['arms']['geometry_utility']['success']==long['arms']['free_utility']['success'] else '')
    clocks=patterns(study/'foundation_outcomes')
    if clocks and clocks['identical']==clocks['n']:
        terminal+=f' On {clocks["n"]} subsequent full native rollouts, both outcome-trained heads chose exactly the same schedules; following the first block each always waited until ten. A perfect score on this particular panel can therefore be attained with a constant asymmetric clock.'
    cad=read(study/'static_cadence/results.json')
    donor=read(archive/'multichunk/foundation/donor_clock/metrics.json')
    borrowed=''
    if donor.get('n')==32:
        c=donor['contrasts']['geometry_minus_donor']['all'];lo,hi=c['ci']
        borrowed=(f' Replaying the entire timing pattern from the other start of the same instruction completed {c["donor_success"]}/32. '
                  f'Live geometry won {c["wins"]} and lost {c["losses"]} against borrowed timing (task interval {100*lo:.1f} to {100*hi:.1f} percentage points). '
                  'Borrowed timing also solved the bowl placement missed by fixed eight.')
    if cad and cad['n']==72:
        x=cad['arms']
        detailed+=f' On the first starting state of every instruction, constant nine then seven and ten then six completed {x["first9"]["success"]}/72 and {x["first10"]["success"]}/72, respectively. Learned turns completed {x["geometry"]["success"]}/72 on those same starts.'
        if not any(cad['paired']['first10'][k] for k in ('wins','losses')):
            detailed+=' The constant ten-then-six rule and learned turns produced the same binary outcome on every one of these 72 starts.'
    pixel=read(study/'pixel_clock/results/deployment.json')
    rgb=''
    if pixel:
        a=pixel['levels']['8']['arms']
        rgb=(f'We also trained a raw-image encoder jointly with the mixer using 1,920 source cost windows. On '
            f'{pixel["n"]} untouched expert histories, swapping the external RGB sequence with one from another demonstration of the same instruction changed '
            f'{a["geometry"]["donor_changed"]} geometric choices. With the real RGB, the learned-turn error was {a["geometry"]["cost"]:.5f}, '
            f'the direct-gate error {a["direct"]["cost"]:.5f}, and fixed-eight error {pixel["fixed8"]:.5f}. '
            'A gradient into the camera and a change in decisions establish that the image path participates in learning. The expert-action endpoint tests whether its placement helps.')
    event=read(study/'contact_forks/sampling.json')
    targeted=''
    if event:
        ep=event['train'];v=ep['event'];u=ep['uniform']
        targeted=(f'An exploratory paired collection concentrated on the first block where the current motor plan predicted a gripper sign change. '
                  f'On the same {v["n"]} source starts, the number of terminal-outcome disagreements changed from '
                  f'{u["early_only"]+u["late_only"]} to {v["early_only"]+v["late_only"]}. Its source split, fallback deadline and held-out panel were registered before collection.')
    noise=read(archive/'foundation_redraw/results.json')
    stochastic=''
    if noise:
        v=noise['oracle']['fraction_original_gain_survives'];lo,hi=v['task95']
        stochastic=(f'We ran the same six motor queries on each of {noise["windows"]} untouched histories with two independent new noise draws. '
                    f'The cut with the lowest expert-action error on the first draw retained {100*v["estimate"]:.1f}\\% of its original gain over fixed eight '
                    f'on the new draws (95\\% task interval {100*lo:.1f} to {100*hi:.1f}\\%). ')
        crossed=read(archive/'foundation_redraw/crossed_results.json')
        if crossed:
            component=crossed['initial_share_of_preference_noise']['estimate']
            stochastic+=(f'Crossing the first and replacement plans attributed {100*(1-component):.1f}\\% of the variance in relative cut preferences to the replacement draw. '
                         'At deployment that plan has yet to be sampled when the robot decides to replan.')
    correction=expected_replacement(archive)
    if correction:stochastic+='\n\n'+correction
    text=Path(__file__).with_name('short_paper.tex').read_text()
    for key,value in dict(RESULT=result,CLAIM=claim,DETAIL=detailed,CASES=cases,TERMINAL=terminal,RGB=rgb,CONTACT=targeted,BORROWED=borrowed,CONTENT=content_control(archive),NOISE=stochastic).items():
        text=text.replace('[['+key+']]',value)
    (out/'short-paper.tex').write_text(text)
    for _ in range(2):
        run=subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode','short-paper.tex'],cwd=out,capture_output=True)
        if run.returncode:raise RuntimeError(run.stdout.decode(errors='replace')[-2000:])
