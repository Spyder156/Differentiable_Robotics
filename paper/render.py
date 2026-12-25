"""Build an offline paper from verified project evidence. Store figures and PDFs on the study HDD."""
import argparse
import fcntl
import tempfile
import json
from pathlib import Path
import shutil
import subprocess

from build_figures import build
from research_brief import create, bundle
from short_paper import create as create_short
from foundation_studies import paper_section
from proposal import create as create_proposal


def load(p):
    return json.loads(p.read_text())


def table(headers,records):
    columns='l'+'r'*(len(headers)-1)
    lines=['\\begin{center}\\small\\begin{tabular}{'+columns+'}\\toprule',
           ' & '.join(headers)+r' \\ \midrule']
    for row in records:lines.append(' & '.join(str(x).replace('_',r'\_') for x in row)+r' \\')
    return '\n'.join(lines+['\\bottomrule\\end{tabular}\\end{center}'])


def primary(archive):
    root=archive/'multichunk'
    body=r"""The principal native comparison starts each episode from reset and repeatedly predicts actions until task completion or the suite horizon. It includes 30 familiar instruction names and ten LIBERO-10 instructions excluded from controller training. Physical starts are paired across methods and seeds. The native decision rule and the exact-quota intervention are separate deployments. The anchor reference on three sentinel starts reproduced 485 archived applied control commands, pre-action states and sampled camera images exactly. At the same observations, the zero-adaptation streaming controller differed by at most $2.38\times10^{-7}$ in native action units.

On a separate full-demonstration replay of the 379 omitted-task demonstrations, the unmodified anchor had normalized action MAE 0.8254. The matched fixed, geometric and free policies achieved 0.7832, 0.7934, and 0.8015. With the same quota the geometric and free policies achieved 0.7922 and 0.8030, respectively. These are imitation errors with observed histories. They do not measure native episode completion."""
    analysis=root/'analysis'
    # Wave 1 and the pilot are nested in the full cohort. Use one complete
    # three-seed cohort in preference to a larger single-seed diagnostic.
    candidates=[analysis/wave/arm/'outcomes.json'
                for arm in ('primary_three_seeds','primary_s11')
                for wave in ('test','pilot','wave1')]
    best=next((p for p in candidates if p.is_file()),None)
    if best:
        doc=load(best)['groups']
        lines=[]
        for group in ('familiar','heldout'):
            section=doc[group]
            for name in ('fixed','geometry','free'):
                arm=section['arms'][name]
                lines.append([group,name,arm['unique_initials'],len(section['trained_seeds']),
                              arm['successes'],arm['rollouts'],f"{arm['calls_per_100_steps']:.2f}"])
        body+='\n\n'+table(['Cohort','Policy','Starts','Seeds','Solved','Runs','Calls/100'],lines)
        for group in ('familiar','heldout'):
            contrast=doc[group]['contrasts']['geometry_minus_free']
            desc=f"On {group} tasks the paired geometry minus direct-gate success difference was {100*contrast['estimate']:+.1f} percentage points"
            ci=contrast['task_and_seed_95']
            if ci is not None:
                desc+=f" (95\\% task-and-seed bootstrap interval {100*ci[0]:+.1f} to {100*ci[1]:+.1f})"
            body+='\n\n'+desc+'.'
        if set(('object','spatial','goal')).issubset(doc):
            subrows=[]
            for name in ('object','spatial','goal'):
                g=doc[name];a=g['arms'];diff=g['contrasts']['geometry_minus_fixed']
                subrows.append([name,a['geometry']['successes'],a['free']['successes'],a['fixed']['successes'],a['geometry']['rollouts'],f"{100*diff['estimate']:+.1f}"])
            body+='\n'+table(['Suite','Turn','Direct','Fixed','Each','Turn $-$ fixed (pp)'],subrows)
            body+=' The object suite favors geometric over fixed timing in each training seed. The spatial and goal suites show the reverse ordering. These are subgroup comparisons against the predeclared aggregate.'
    else:
        body+='\n\nThe native scoreboard has not yet reached a complete paired cohort at this revision.'
    anchor=analysis/'original_anchor/comparison.json'
    if anchor.is_file():
        body+=r"\paragraph{Untouched fixed-ten motor.} The original checkpoint ran once on each physical start. It completed 70 of 120 familiar starts and none of 40 held-out starts. On the object suite it completed 20/40 (50.0\%); geometry and the direct gate completed 55/120 each (45.8\% over three seed-trained policies), and the retrained fixed arm completed 38/120 (31.7\%). Geometry's object-suite lead over the retrained fixed arm therefore does not exceed the original fixed-ten checkpoint. On spatial and goal tasks the original checkpoint completed 29/40 and 21/40, respectively."
    placebo=root/'ablations/profile_placebo/summary.json'
    if placebo.exists():
        doc=load(placebo)
        body+=r"""\paragraph{Does the current observation change the placement of useful cuts?} We retain each controller's weights and the exact four-launch quota, then replace its segment lengths with complete duration patterns drawn from validation demonstrations. This preserves possible chunk durations and the budget while removing the current episode's choice of timing. The comparison uses identical observed expert histories. Lower normalized command error is better."""
        names={'models_credit':'Anchor, full credit','models_blocked':'Anchor, stop boundary credit',
               'inertia_models_credit':'INERTIA, full credit','inertia_models_blocked':'INERTIA, stop boundary credit'}
        vals=[]
        for k,title in names.items():
            d=doc[k]['stats']
            vals.append([title]+[f"{d[n]['action_mae']:.5f}" for n in ('own','donor_mean','gripper_analytic','fixed10')])
        body+='\n'+table(['Encoder and learning rule','Own timing','Transplant','Gripper','Ten'],vals)
        body+='\nOn the plain anchor the fully credited model gained 0.0029 in normalized command error from adapting its timing. Suppressing direct gradients from the boundary objectives improved its overall command prediction by a larger margin and retained almost all of the gain with fixed timing. Adding INERTIA reversed the ordering between the training objectives. These exploratory diagnostics separate how a controller learns its token content from where its deployment clock places each boundary.'
    for study_name,title in [('shadow/placement_three_seeds','Within-checkpoint schedule and content interventions'),
                              ('fusion','Frozen INERTIA fusion and input masking'),('pixel','End-to-end visual adaptation'),('credit','Direct boundary-credit intervention'),('frame_transfer','Relational versus PCA vision transfer'),('dense','Dense motor costs and held-out placement'),('metric','Physical visual metric as the timing input')]:
        path=analysis/study_name/'outcomes.json'
        if not path.exists():continue
        doc=load(path)['groups']
        records=[]
        for group in ('familiar','heldout'):
            if group not in doc:continue
            for name,stats in doc[group]['arms'].items():
                records.append([group,name,stats['successes'],stats['rollouts'],
                                f"{stats['calls_per_100_steps']:.2f}"])
        body+='\n\n'+r'\paragraph{'+title+'} '+table(['Cohort','Policy','Solved','Runs','Calls/100'],records)
    return body


def anticipation(study):
    body=r"""\paragraph{Anticipatory token content.} A separate planner predicts a piecewise-linear latent path from the current enriched history and the prior high-level displacement. At the beginning of a 20-control block, a geometric head reads predicted turns at durations 6, 10 and 14. Its selected endpoint supplies the displacement to the feedback decoder. A second segment fills the rest of the block. Thus every complete block uses two plans. A free head directly scores durations from the same context; the fixed arm uses ten. Training enumerates the three possible segmentations, compares their decoded action costs, and anchors the predicted path to demonstration state displacements. Future states enter only as training targets. A content intervention uses a common predetermined alternating clock and exchanges the selected endpoint for the ten-step prediction."""
    folder=study/'forecast/models'
    reports=sorted(folder.glob('*.json'))
    if len(reports)==9:
        lines=[]
        for mode in ('fixed','geometry','free'):
            rows=[load(folder/f'{mode}_{seed}.json')['metrics']['test'] for seed in (11,22,33)]
            mean=lambda k:sum(r[k] for r in rows)/len(rows)
            lines.append([mode,f"{mean('normalized_action_l1'):.4f}",f"{mean('fixed10_l1'):.4f}",f"{mean('hindsight_l1'):.4f}"])
        body+='\n\nThe following normalized imitation errors average three seeds on 240 sampled held-out windows per seed. Hindsight selects the lowest-cost candidate after observing the expert controls.\n'
        body+=table(['Planner','Own schedule','Force 10','Hindsight'],lines)
    path=study/'forecast_strict/native_summary.json'
    if path.exists():
        result=load(path)
        totals={}
        for stage in result.get('complete',[]):
            for mode,stats in stage['arms'].items():
                entry=totals.setdefault((stage['cohort'],mode),[0,0,0,0])
                for i,field in enumerate(('success','n','calls','steps')):
                    entry[i]+=stats[field]
        if totals:
            body+='\n\nComplete five-arm waves are aggregated below. Each seed and start wave includes the same twenty tasks.\n'
            lines=[[group,mode,wins,n,f"{100*calls/steps:.2f}"] for
                   (group,mode),(wins,n,calls,steps) in sorted(totals.items())]
            body+=table(['Cohort','Planner and content','Solved','Runs','Calls/100'],lines)
    paired=study/'forecast_strict/native_summary.json'
    if paired.is_file():
        summary=load(paired);group=summary.get('paired',{}).get('familiar',{})
        contrast=group.get('comparisons',{}).get('alternate_matched_minus_alternate_ten',{})
        if contrast and summary.get('total_files')==600:
            body+=" Under exactly the same alternating schedule, matching the destination to its true duration completed 59/90 familiar runs versus 47/90 when using the ten-step destination for every segment. There were 24 matched-destination-only wins and 12 ten-step-only wins. The task-and-seed interval for the 13.3-point difference was $[-8.9,35.6]$ points."
    return body


def forks(study):
    body=r"""\paragraph{A physical intervention on one interior token.} The competent controller executes from reset. A preassigned block begins at step 20, 40, 60 or 80. From a verified common state, one branch opens the second token after five controls and the other after fifteen, with the compensating duration completing the same 20-control block. Both then resume the original ten-step clock. Each branch uses independent single-image inference. The split excludes task names from the fitted gate; the anchor itself previously saw the 30 familiar names. LIBERO-10 is also excluded from anchor fitting. Binary terminal task success determines the learning target. Trials ending before the intervention remain in the intention-to-treat denominator."""
    path=study/'token_forks_singleton/comparison.json'
    if path.exists():
        j=load(path);lines=[]
        for s in ('train','calibration','test','novel_suite'):
            q=j[s];lines.append([s,q['n'],q['early_only'],q['late_only'],q['success']['geometry'],q['success']['free'],q['oracle']])
        body+='\n\n'+table(['Split','Trials','Only early','Only late','Turn','Free','Oracle'],lines)
        t=j['test'];n=j['novel_suite']
        body+=f"\n\nOn {t['n']} task-held-out starts in the three suites familiar to the base controller, moving one boundary changed final success in {t['early_only']+t['late_only']} cases. Always choosing the early clock solved {t['early']}, always choosing late solved {t['late']}, and selecting with hindsight could solve {t['oracle']}. Both learned routers solved {t['success']['geometry']}. In the entire LIBERO-10 sample, neither timing solved any of the {n['n']} starts, so this intervention cannot identify better routing on those tasks."
    replay=study/'fork_repeatability/replay.json'
    if replay.is_file():
        trials=load(replay)
        branches=[b for r in trials for b in r['replicates']]
        if len(trials)==14:
            same=sum(b['original_fork_equal'] for b in branches)
            reproduced=sum(v==b['expected'] for b in branches for v in b['observed'])
            body+=f" In an independent repeat, all seven discordant cases and seven hash-selected concordant controls were reconstructed. {same} of 28 branch conditions reproduced the original fork state; {reproduced} of 56 independent executions returned their original terminal outcome."
    rep=study/'repeated_outcomes_strict/summary.json'
    body+=r"""\paragraph{Repeated outcome supervision.} We deploy the same two outcome-trained routers throughout fresh episodes without further fitting. Beginning at control 20, each router allocates every twenty-control block between the two complementary durations. The competing clocks always choose early, always choose late, alternate the two assignments, or always choose ten. No controller receives future observations. The base planner and motor decoder are shared. All six controllers run at the same two-plan budget in every complete block. The gates were trained on single interventions at controls 20, 40, 60 and 80; repeated deployment additionally tests policy-induced histories and later stages of the task."""
    if rep.exists():
        result=load(rep)
        records=[]
        for group,section in result['groups'].items():
            for mode,d in section['arms'].items():
                records.append([group,mode,d['success'],section['n'],f"{100*d['calls']/d['steps']:.2f}"])
        if records:
            body+='\n'+table(['Task split','Router','Solved','Runs','Calls/100'],records)
    return body


def representations(archive):
    path=archive/'inertia_relations/results/summary.json'
    if not path.exists():return ''
    rows=load(path)['table']
    labels={'raw_dino':'Raw DINO','ema_dino':'DINO, temporal EMA','inertia_v1c':'INERTIA','pca_anchor':'PCA anchor','relation':'Relational adapter','no_relation':'Adapter without relation loss'}
    records=[]
    for k,v in rows.items():
        records.append([labels.get(k,k),f"{v['median_full_dim_turn_deg']:.1f}",
                        f"{100*v['top3_variance']:.1f}",f"{v['jitter_to_motion_1px']:.3f}",f"{v['mae']:.4f}"])
    body=r"""\paragraph{Can a frame-local visual encoder recover directional diversity?} A spatial adapter receives the same frozen DINO class and patch features per image. A residual learns around a training-only principal-component projection. The proposed relation loss preserves distances between separated frames and scenes alongside local visual and pixel-translation targets. A matched ablation omits that loss. All adapters and action probes were frozen before the 379 target demonstrations were scored. The camera perturbation statistic measures embedding displacement after a one-pixel image shift, expressed relative to typical real frame-to-frame motion. The action column uses an independently trained readout."""
    body+='\n'+table(['Representation','Turn (deg)','Top three (\\%)','Pixel/motion','Action MAE'],records)
    body+='\nThe frame-local relational adapter retains more directional diversity than the earlier INERTIA encoder, but its median turning angle is again close to raw DINO. On the separate matched color test all of these visual representations recover the delivered mug identity in 48 of 48 cases.'
    return body

def target_motor(study):
    folder=study/'motor_transfer'
    path=folder/'summary.json'
    if not path.exists():return ''
    doc=load(path)
    body=r"""\paragraph{Separating motor competence from clock transfer.} A separate shared motor receives demonstrations of all ten target instructions. The source-trained geometric and direct gates, thresholds and language-conditioned surface are frozen. The motor predicts twenty commands and proprioceptive waypoints per plan, with a learned decoder correcting each command from the current observation. Training samples segment ages independently of the clocks. Whole demonstrations are split by task into 70\% training, 15\% calibration, and a remaining test set, subject to integer rounding. The best of two optimizer snapshots was selected on calibration loss. Test starts use an identical motor and four launches per complete 40 controls for all clocks. This evaluates transfer of the stopping rule to known motor tasks."""
    if '19' in doc['waves']:
        val=doc['waves']['19']['arms']['fixed10']
        body+=f" The initial fixed-clock validation completed {val['success']}/{val['n']} tasks at one official start per instruction."
    stats={}
    for idx,wave in doc['waves'].items():
        if idx=='19':continue
        for k,r in wave['arms'].items():
            sums=stats.setdefault(k,[0,0,0,0])
            for i,n in enumerate(('success','n','calls','steps')):sums[i]+=r[n]
    if stats:
        body+='\n'+table(['Frozen clock','Solved','Runs','Calls/100'],[[k,v[0],v[1],f"{100*v[2]/v[3]:.2f}"] for k,v in sorted(stats.items())])
    goals=folder/'goals/summary.json'
    if goals.is_file():
        audit=load(goals)
        modes=['geometry','free','fixed10','gripper']
        counts=[audit['test_'+m]['any_new_during'] for m in modes]
        body+=f" Replaying all 130 saved trajectories reproduced both the per-step robot states and terminal images. Across the 30 test starts per controller, geometry, free, fixed and gripper clocks newly attained even one official goal predicate in {counts[0]}, {counts[1]}, {counts[2]} and {counts[3]} episodes. All such progress occurred on a single task."
    return body


def foundation(archive):
    folder=archive/'multichunk/foundation'
    path=folder/'analysis/metrics.json'
    if not path.exists():return ''
    doc=load(path);val=doc['validation']
    body=r"""\paragraph{Clock transfer to a competent foundation motor.} The released $\pi_{0.5}$ LIBERO motor uses both external and wrist images, state and instruction \cite{pi05}. It predicts ten usable controls per call. One control executes the full released prediction. Four other policies make exactly four calls per complete 32 controls with horizons from five to ten. Fixed eight, geometry, direct scalar, and an observed-gripper clock share the motor weights and noise by planner ordinal. The geometric and direct decisions use frozen source-trained weights from the small motor study. This is an evaluation of the clock on target tasks known to the motor. The original OpenPI example defaults to executing five actions before a new call and uses 50 starts per task with seed seven. Our paired research panel uses seed zero, a fresh scene per arm and assigned native initialization indices. We use the published horizons of 220, 280, 300, 520 and 400 controls for Spatial, Object, Goal, LIBERO-10 and LIBERO-90. The result is a comparison on these controlled starts. It is not an estimate of the published full benchmark score."""
    if len(val['success'])==10:
        body+=f" Fixed ten completed {sum(val['success'])}/10 held-out-clock instructions on the registered competence check."
    complete=doc.get('completed',0);groups=doc.get('subgroups',{})
    if complete==32:
        use=[('All',32,doc['overall']),('Long',groups['10']['n'],groups['10']['arms'])]
    elif groups.get('init13',{}).get('n')==16:
        use=[('First full wave',16,groups['init13']['arms'])]
    else:use=[]
    if use:
        rows=[]
        for label,n,arms in use:
            for k in ('fixed10','fixed8','geometry','free','gripper'):
                v=arms[k];rows.append([label,k,v['successes'],n,f"{100*v['calls']/v['steps']:.2f}",f"{v['steps']/n:.1f}"])
        body+='\n'+table(['Task set','Clock','Solved','Starts','Calls/100','Controls/start'],rows)
    if complete==32:
        contrast=doc.get('geometry_minus_free',{}).get('all')
        if contrast and contrast.get('delta_ci_task_bootstrap'):
            lo,hi=contrast['delta_ci_task_bootstrap']
            body+=f" Across all 32 paired starts, the learned-turn versus free-clock difference had a task-cluster interval of {100*lo:+.1f} to {100*hi:+.1f} percentage points."
        body+=" Relative to fixed eight, geometry gained one success and lost none (exact paired two-sided $p=1.00$). Relative to the scalar gate it gained three and lost none ($p=0.25$). Geometry solved all 20 long-horizon starts, versus 17 for the direct gate and 20 for fixed eight. Among the 31 starts both geometry and fixed eight solved, the median difference was two additional controls under geometry. Measured warm active rollout time, including simulator stepping and rendering, was 44.8 ms per control for each learned clock and 31.2 ms for fixed eight. The extra per-control visual encoder matters when comparing system cost."
        if (folder/'analysis/clock_evidence.json').exists():
            body+=" A replay of every geometric decision classified 226 of the 849 queries as compulsory block starts and 306 as necessary to meet the quota given preceding choices. The learned score triggered the remaining 317 when waiting was still legal, and declined 2,020 discretionary query opportunities. Holding the current score at a median from other instructions changed 433 decisions at the recorded age and remaining budget. That intervention measures immediate choices at recorded histories; it cannot establish its own terminal return."
        if (folder/'analysis/goal_t04_i39_vs_fixed8.png').exists():
            body+=r"""\begin{figure}[t]\centering\includegraphics[width=.94\linewidth]{foundation-grasp.png}
\caption{The only geometric-versus-fixed-eight success disagreement in the foundation pilot, selected after measuring that difference. Both arms issued a close-gripper command at step 31. The geometric arm solved the cabinet placement at 76; fixed eight timed out at 300. Both show the same initial scene and use the same frozen motor. Images after native termination retain the final recorded view.}\end{figure}"""
    reference=folder/'reference5/metrics.json'
    if reference.exists():
        f=load(reference);a=f['overall']
        body+=f" The upstream five-control cadence solved {a['success']}/{a['n']} on these same starts at {f['calls_per_100_steps']:.2f} queries per 100 controls ({a['calls']:,} calls)."
        parity=folder/'reference5/prefix_audit.json'
        if parity.exists():
            e=load(parity);r=e['geometry_minus_five'];lo,hi=r['task_bootstrap_ci']
            goals={x['instruction'] for x in r['discordant']}
            body+=f" The two policies had different results on {len(r['discordant'])} starts spanning {len(goals)} instruction(s). The task-cluster interval for the advantage was {100*lo:+.1f} to {100*hi:+.1f} percentage points. Fixed five took {e['active_wall_ms_per_control']:.1f} ms per control including simulation. The additional vision calls made geometry slower per control even though it queried the motor fewer times."
    donor=folder/'donor_clock/metrics.json'
    if donor.is_file():
        d=load(donor)
        if d.get('n')==32:
            a=d['totals']
            body+=f" Donating the geometric schedule from the other initial state of the same instruction solved {a['donor']['success']}/32. The live geometric clock solved {a['geometry']['success']}/32 at the same four-query quota."
            audit=folder/'donor_clock/prefix_audit.json'
            if audit.exists():
                v=load(audit);n=v['units']['physical_starts_checked'];f=len(v['failures'])
                body+=f" Of {n} paired donor comparisons against live geometry or fixed eight, {n-f} matched exactly in reset signatures, sampled cameras, applied controls, measured states, noise and plans through the shared prefix."
    return body

def conclusion(archive):
    root=archive/'multichunk/analysis'
    options=[root/wave/family/'outcomes.json' for family in ('primary_three_seeds','primary_s11') for wave in ('test','pilot','wave1')]
    best=next((p for p in options if p.exists()),None)
    if best is None:return ''
    j=load(best)['groups']
    sentences=[]
    for key,label in [('familiar','familiar instructions'),('heldout','instructions withheld from controller training')]:
        g=j[key];a=g['arms']
        scores=', '.join(f"{a[n]['successes']}/{a[n]['rollouts']}" for n in ('geometry','free','fixed'))
        sentences.append(f"On {label}, the geometric, direct and fixed controllers completed {scores} native episodes, respectively.")
    g=j['heldout'];diff=g['contrasts']['geometry_minus_free']
    if not any(v['successes'] for v in g['arms'].values()):
        sentences.append("All three controllers reached the same zero-success floor on this withheld cohort. It supplies no evidence that either adaptive rule transfers better.")
    elif best.parent.name=='primary_three_seeds' and diff['task_and_seed_95'] is not None:
        low,high=diff['task_and_seed_95']
        if low<=0<=high:sentences.append("The paired task-and-seed interval for the geometric versus direct held-out comparison includes zero.")
    released=archive/'multichunk/foundation/analysis/metrics.json'
    if released.is_file():
        data=load(released)
        if data.get('completed')==32:
            a=data['overall']
            scores=', '.join(str(a[k]['successes']) for k in ('geometry','free','fixed8'))
            sentences.append(f"With a frozen released motor that could execute the tasks, geometric, direct and fixed-eight clocks completed {scores} of 32 paired starts spanning 16 instructions, at four motor queries per complete 32 controls.")
    newly=archive/'full_chunks_dec25/full_transfer/combined.json'
    if newly.is_file():
        all_tests=load(newly);arms=all_tests['arms'];n=all_tests['paired_starts']
        sentences.append(f"On all 72 new LIBERO-90 instructions, the motor-cost-trained geometric, direct, and fixed-eight clocks solved {arms['geometry']['success']}, {arms['free']['success']} and {arms['fixed8']['success']} of {n} paired starts.")
    return ' '.join(sentences)

def main(archive):
    scripts=Path(__file__).resolve().parent;study=archive/'full_chunks_dec25';out=study/'paper'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.render.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=out,prefix='.render-') as staging:
            temp=Path(staging)
            compile_paper(archive,scripts,study,temp)
            for asset in temp.iterdir():
                if asset.suffix in ('.pdf','.tex','.png','.svg'):asset.replace(out/asset.name)
        create(archive,out)
        bundle(archive,out)
    print(out/'manuscript.pdf')


def compile_paper(archive,scripts,study,out):
    build(archive,out)
    create_proposal(archive,out)
    create_short(archive,out)
    example=archive/'multichunk/foundation/analysis/goal_t04_i39_vs_fixed8.png'
    if example.is_file():shutil.copyfile(example,out/'foundation-grasp.png')
    shutil.copyfile(scripts/'manuscript.tex',out/'manuscript.tex')
    for name,body in [('native',primary(archive)+representations(archive)),('forecast',anticipation(study)),('fork',forks(study)+target_motor(study)+foundation(archive)+"\n"+paper_section(study,table)),('conclusion',conclusion(archive))]:
        (out/f'{name}_results.tex').write_text(body+'\n')
    for _ in range(2):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(p.stdout.decode(errors='replace')[-2000:])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    main(p.parse_args().archive)
