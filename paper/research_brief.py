"""Build the internal research brief and its offline evidence links."""
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile

from transfer_evidence import export as export_transfer
from fork_viewer import build_foundation
from foundation_studies import brief_rows, content_control
from clock_controls import expected_replacement
from strong_replays import build as motor_replays


def native(archive):
    root=archive/'multichunk/analysis'
    for family in ('primary_three_seeds','primary_s11'):
        for wave in ('test','pilot','wave1'):
            p=root/wave/family/'outcomes.json'
            if not p.is_file():continue
            result=json.loads(p.read_text())
            rows=[]
            for g,group in [('familiar','Familiar instructions'),('heldout','Ten new instructions')]:
                s=result['groups'][g]['arms'];k=s['geometry']
                val=lambda m:f"{s[m]['successes']} / {s[m]['rollouts']}"
                rows.append(f"<tr><th>{group}</th><td>{k['unique_initials']}</td><td>{val('geometry')}</td><td>{val('free')}</td><td>{val('fixed')}</td></tr>")
            return '<table><thead><tr><th>Task set</th><th>Distinct starts</th><th>Learned turns</th><th>Direct gate</th><th>Fixed chunks</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table><p>'+html.escape(content_control(archive))+'</p>'
    return '<p>The locked native comparison is accumulating. The table appears after all three trained methods have finished the same registered starts.</p>'


def create(archive,out):
    study=archive/'full_chunks_dec25'
    root=archive/'multichunk/analysis'
    candidates=[root/wave/'primary_three_seeds/native-rollouts.html' for wave in ('test','pilot','wave1')]
    candidates.append(root/'illustrative-native-pair/native-rollouts.html')
    viewer=next((p for p in candidates if p.is_file()),None)
    if viewer:
        shutil.copyfile(viewer,out/'native-rollouts.html')
        picture=viewer.parent/'paired-rollouts.png'
        if picture.is_file():shutil.copyfile(picture,out/'paired-rollouts.png')
    appendix=root/'native-evidence-complete.zip'
    if not appendix.is_file():appendix=root/'native-evidence.zip'
    if appendix.is_file():shutil.copyfile(appendix,out/'native-evidence.zip')
    diagnostic=archive/'multichunk/reset_audit/reset_drift.png'
    if diagnostic.is_file():shutil.copyfile(diagnostic,out/'reset-drift.png')
    first=archive/'multichunk/analysis/control_pilot/destination-first-fork.html'
    if first.is_file():shutil.copyfile(first,out/'destination-change.html')
    for rel,name in [('inertia_metric/index.html','visual-metric.html'),('dense_cut/index.html','dense-timing.html'),('metric_router/index.html','router-trajectory.html')]:
        if (archive/rel).is_file():shutil.copyfile(archive/rel,out/name)
    wrist=archive/'inertia_multiview'
    if all((wrist/n).is_file() for n in ('index.html','viewer.js','paired_camera.pdf')):
        target=out/'paired-cameras';target.mkdir(exist_ok=True)
        for name in ('index.html','viewer.js','paired_camera.pdf'):shutil.copyfile(wrist/name,target/name)
    fast=archive/'fast_surface'
    if all((fast/n).is_file() for n in ('index.html','evidence.js','fast_camera.pdf','summary.json','native_summary.json')):
        target=out/'fast-camera';target.mkdir(exist_ok=True)
        for n in ('index.html','evidence.js','fast_camera.pdf','summary.json','native_summary.json'):shutil.copyfile(fast/n,target/n)
    pixel=study/'pixel_clock/display'
    for name in ('pixel-clock-with-shared-replay.html','index.html'):
        if (pixel/name).is_file():
            shutil.copyfile(pixel/name,out/'pixel-credit.html')
            break
    if (study/'pixel_native/viewer.html').is_file():
        shutil.copyfile(study/'pixel_native/viewer.html',out/'pixel-rollouts.html')
    if (study/'pixel_prefix/viewer.html').is_file():
        shutil.copyfile(study/'pixel_prefix/viewer.html',out/'pixel-repeat.html')
    redraw=archive/'foundation_redraw'
    redraw_files=('index.html','evidence.js','noise_audit.pdf','registration.json','results.json','crossed_results.json')
    if all((redraw/n).is_file() for n in redraw_files):
        target=out/'motor-noise';target.mkdir(exist_ok=True)
        for n in redraw_files:shutil.copyfile(redraw/n,target/n)
    expected=archive/'expected_replacement'
    expected_files=('index.html','evidence.js','expected_utility.pdf','registration.json','results.json')
    if all((expected/n).is_file() for n in expected_files):
        target=out/'expected-plans';target.mkdir(exist_ok=True)
        for n in expected_files:shutil.copyfile(expected/n,target/n)
    state=archive/'inertia_state/index.html'
    if state.is_file():shutil.copyfile(state,out/'physical-visual-events.html')
    encoder=archive/'inertia_relations/index.html'
    if encoder.is_file():shutil.copyfile(encoder,out/'encoder-replay.html')
    foundation=archive/'multichunk/foundation/analysis'
    replay_count=motor_replays(archive,out)
    transfer_count=export_transfer(study,out)
    fork_count=build_foundation(study,archive,out/'foundation-forks.html')
    contact_count=build_foundation(study,archive,out/'gripper-forks.html',contact=True)
    ftext=''
    if (foundation/'metrics.json').is_file():
        metrics=json.loads((foundation/'metrics.json').read_text())
        if len(metrics['validation']['success'])==10:
            n=sum(metrics['validation']['success'])
            ftext=f'<section><h2>A motor that can solve the new tasks</h2><p>The public π0.5 motor completed <strong>{n}/10</strong> of the long-horizon validation tasks at one prescribed start each, executing all ten real commands of each prediction. The matched comparison then holds the motor fixed and gives each timing rule four calls per 32 controls. Each rule sees the same candidate physical start. Both camera views and the final success are recorded.</p>'
            if (foundation/'viewer.html').is_file() and metrics.get('completed',0)>=16:
                shutil.copyfile(foundation/'viewer.html',out/'foundation-rollouts.html')
            if (out/'foundation-rollouts.html').is_file():ftext+='<p><a href="foundation-rollouts.html">Replay the released motor under the five clocks →</a></p>'
            groups=metrics.get('subgroups',{})
            wave=metrics.get('overall') if metrics.get('completed')==32 else groups.get('init13',{}).get('arms') if groups.get('init13',{}).get('n')==16 else None
            if wave:
                n=32 if metrics.get('completed')==32 else 16
                ftext+=f'<p>Across {n} paired starts, learned turns solved <strong>{wave["geometry"]["successes"]}/{n}</strong>, the direct gate solved <strong>{wave["free"]["successes"]}/{n}</strong>, and fixed eight solved <strong>{wave["fixed8"]["successes"]}/{n}</strong>. The previous-gripper clock solved {wave["gripper"]["successes"]}/{n}. The full ten-command plan used a different call budget and solved {wave["fixed10"]["successes"]}/{n}.</p>'
            donated=foundation.parent/'donor_clock'
            if (donated/'viewer.html').is_file() and (donated/'metrics.json').is_file():
                d=json.loads((donated/'metrics.json').read_text())
                shutil.copyfile(donated/'viewer.html',out/'donated-timing.html')
                ftext+=f'<p><strong>Does the robot need to choose its own timing on each attempt?</strong> We replayed the timing from a different start of the same instruction. It still solved {d["totals"]["donor"]["success"]}/{d["n"]}, including the cabinet placement pictured below. Live timing gained one placement, putting both moka pots on the stove. This narrows what we can infer from the pilot. <a href="donated-timing.html">Compare the actual online, donated, and fixed-eight rollouts →</a></p>'
            case=foundation/'goal_t04_i39_vs_fixed8.png'
            if case.exists():
                shutil.copyfile(case,out/'foundation-grasp.png')
                ftext+='<figure><img loading="lazy" src="foundation-grasp.png" alt="External and wrist camera timelines for the same bowl and cabinet episode under two timing rules"><figcaption>The only geometry-versus-fixed-eight disagreement in the 32-start pilot. Both policies closed the gripper at step 31. With learned turns the robot completed the placement at 76. With fixed eight the bowl was on the table at step 80, and the rollout timed out at 300. This example was selected because the two task outcomes differ.</figcaption></figure>'
            annotated=foundation/'clock_decisions.pdf'
            if annotated.is_file():
                shutil.copyfile(annotated,out/'grasp-decisions.pdf')
                ftext+='<p><a href="grasp-decisions.pdf">Inspect each requested and compulsory query in the native grasp</a>. The learned score requested new plans at controls 38 and 44. The ten-action limit required the next query at 54.</p>'
            ftext+=brief_rows(study)
            pixels=study/'pixel_clock/results/deployment.json'
            if pixels.is_file():
                v=json.loads(pixels.read_text());a=v['levels']['8']['arms'];g=a['geometry'];d=a['direct']
                ftext+=(f'<h3>Does giving the camera direct task credit fix the cuts?</h3><p>We backpropagated the actual action cost into the camera encoder and mixer. At 1,920 training windows, replacing the camera stream with one from another episode of the same instruction changed {g["donor_changed"]}/{v["n"]} geometric decisions. On the real images the learned-turn error was {g["cost"]:.5f}, the direct gate {d["cost"]:.5f}, and fixed eight {v["fixed8"]:.5f}. Lower is better. The model uses the images, but the changed timing did not reduce average motor error.</p><p><a href="pixel-credit.html">Scrub the robot images, pixel gradients and learned trajectories on all 200 examples →</a></p>')

            if transfer_count:
                ftext+=f'<p><a href="transfer.html">Explore all 72 new instructions and replay any of the {transfer_count} paired starts →</a></p>'
            if (out/'motor-noise/index.html').is_file():
                ftext+='<p><a href="motor-noise/index.html">See whether the best boundary survives a new draw from the motor, on each of 200 histories →</a></p>'
            correction=expected_replacement(archive)
            if correction:ftext+='<h3>Can a less noisy training target teach better boundaries?</h3><p>'+html.escape(correction)+'</p>'
            if correction and (out/'expected-plans/index.html').is_file():
                ftext+='<p><a href="expected-plans/index.html">Inspect both independent draws and the locked choices on 80 new histories →</a></p>'
            native_pixels=study/'pixel_native/outcomes.json'
            if native_pixels.is_file() and (out/'pixel-rollouts.html').is_file():
                p=json.loads(native_pixels.read_text())
                if p.get('n')==10:
                    a=p['arms']
                    ftext+=f'<p>On ten long-task starts, the pixel-trained turns solved {a["geometry"]["success"]}/10, the frozen-image turn model solved {a["frozen_geometry"]["success"]}/10, and fixed eight solved {a["fixed8"]["success"]}/10. The direct gate solved {a["direct"]["success"]}/10 with a trained camera and {a["frozen_direct"]["success"]}/10 with a frozen one. <a href="pixel-rollouts.html">Replay all five controllers from each shared start →</a></p>'
                    if (out/'pixel-repeat.html').is_file():
                        ftext+='<p><a href="pixel-repeat.html">Inspect the single-pixel wrist-camera discrepancy and the rerun with a shared motor proposal →</a></p>'
            if replay_count:
                ftext+=f'<p><a href="motor-studies/index.html">Scrub the three controllers on all {replay_count} completed paired starts →</a></p>'
            if fork_count:
                ftext+=f'<p><a href="foundation-forks.html">Inspect both outcomes of changing one π0.5 replan on all {fork_count} held-out starts →</a></p>'
            if contact_count:
                ftext+=f'<p><a href="gripper-forks.html">Compare the original intervention with a replan near a predicted gripper event on the same {contact_count} starts →</a></p>'
            ftext+='</section>'
    data=json.loads((study/'token_forks_singleton/comparison.json').read_text())
    t=data['test'];unseen=data['novel_suite']
    timing=f"""Moving one boundary changed final success on <strong>{t['early_only']+t['late_only']} of {t['n']} starts</strong> across twelve tasks omitted from gate fitting. The early schedule alone worked in {t['early_only']} cases, and the late schedule alone worked in {t['late_only']}. Always going early solved {t['early']}, always going late solved {t['late']}, and both learned routers solved {t['success']['geometry']}. Choosing after seeing both futures could solve {t['oracle']}. Neither timing solved any of {unseen['n']} starts on instructions also omitted from the base motor policy."""
    replay=study/'fork_repeatability/replay.json'
    if replay.is_file():
        rows=json.loads(replay.read_text())
        pairs=[b for r in rows for b in r['replicates']]
        if len(rows)==14 and all(b['original_fork_equal'] and b['observed']==[b['expected']]*2 for b in pairs):
            timing+=' We independently reran every case where timing changed success and seven controls. All 56 repeat executions reproduced the original terminal outcome.'
    template=(Path(__file__).parent/'research_brief.html').read_text()
    content=native(archive)
    if first.is_file():content+='<p><a href="destination-change.html">Inspect the camera frame and robot command when a new destination replaces the previous one →</a></p>'
    (out/'index.html').write_text(template.replace('{{NATIVE}}',content).replace('{{FORK}}',timing).replace('{{FOUNDATION}}',ftext))


def bundle(archive,out):
    source=Path(__file__).parent;study=archive/'full_chunks_dec25'
    members={p.name:p for p in out.glob('*') if p.suffix in ('.tex','.html','.svg','.png','.pdf') and p.is_file() and 'preview' not in p.name and not p.name.startswith('review_')}
    if (out/'native-evidence.zip').is_file():members['native-evidence.zip']=out/'native-evidence.zip'
    for rel in ('fork_repeatability/protocol.json','fork_repeatability/replay.json','token_forks_singleton/comparison.json','token_forks_singleton/models/lock.json','forecast_strict/native_summary.json','forecast_strict/native_lock.json','repeated_outcomes_strict/summary.json','repeated_outcomes_strict/lock.json','motor_transfer/summary.json','motor_transfer/models/lock.json'):
        p=study/rel
        if p.is_file():members['evidence/'+rel]=p
    base=archive/'multichunk'
    closed=base/'analysis/closure-verified.json'
    if closed.is_file():members['evidence/multichunk/analysis/closure-verified.json']=closed
    for rel in ('offline/summary.json','identity_probe.json','gripper_timing.json','ablations/summary.json','ablations/profile_placebo/summary.json','pooled_rank.json','protocol/PROTOCOL.md','analysis/status.json'):
        p=base/rel
        if p.is_file():members['evidence/multichunk/'+rel]=p
    temporal=archive/'inertia_state'
    for rel in ('results/summary.json','freeze.json','physical/plan.json','physical/analysis/summary.json','physical/analysis/test.json'):
        if (temporal/rel).is_file():members['evidence/inertia_state/'+rel]=temporal/rel
    for rel in ('dense_cut/results/summary.json','dense_cut/parity.json','inertia_metric/results/summary.json','inertia_metric/native_example.pdf','metric_router/jitter/summary.json','metric_router/results/summary.json'):
        if (archive/rel).is_file():members['evidence/'+rel]=archive/rel
    relational=archive/'inertia_relations'
    for rel in ('results/summary.json','protocol.json','probe_freeze.json','freeze.json'):
        if (relational/rel).is_file():members['evidence/inertia_relations/'+rel]=relational/rel
    for rel in ('foundation/protocol.json','foundation/analysis/metrics.json','foundation/analysis/evidence.json','foundation/analysis/clock_evidence.json','foundation/reference5/metrics.json','foundation/donor_clock/metrics.json','foundation/donor_clock/protocol.json','foundation_outcomes/physics_diag/wrist17/report.json'):
        if (base/rel).is_file():members['evidence/multichunk/'+rel]=base/rel
    for rel in ('foundation_clock/protocol.json','foundation_clock/heads/lock.json','foundation_clock/heads/test.json',
                'foundation_clock/outcomes.json','foundation_outcomes/protocol.json','foundation_outcomes/heads/paired.json',
                'foundation_outcomes/heads/lock.json','foundation_outcomes/observation_audit_addendum.json','foundation_outcomes/outcomes.json','unseen_instructions/protocol.json','unseen_instructions/outcomes.json','unseen_instructions/language_parity.json','motor_transfer/goals/summary.json'):
        if (study/rel).is_file():members['evidence/'+rel]=study/rel
    for rel in ('contact_forks/protocol.json','contact_forks/sampling.json','contact_forks/heads/paired.json','contact_forks/heads/lock.json','contact_forks/outcomes.json',
                'pixel_native/protocol.json','pixel_native/outcomes.json','pixel_clock/protocol.json','pixel_clock/results/report.json','pixel_clock/results/deployment.json','pixel_clock/results/placement_diagnostic.json','pixel_clock/results/channels.json'):
        if (study/rel).is_file():members['evidence/'+rel]=study/rel
    for p in (base/'analysis').rglob('outcomes.json'):
        members['evidence/multichunk/'+str(p.relative_to(base))]=p
    for name in ('destination-first-fork.json','destination-first-fork.csv'):
        data=base/'analysis/control_pilot'/name
        if data.is_file():members['evidence/multichunk/analysis/control_pilot/'+name]=data
    for name in ('comparison.json','paired-task-seed.csv'):
        data=base/'analysis/full_contrasts_three_seeds'/name
        if data.is_file():members['evidence/multichunk/analysis/full_contrasts_three_seeds/'+name]=data
    for name in ('protocol.json','selection.json','outcomes.json','native_manifest.sha256'):
        data=study/'pixel_prefix'/name
        if data.is_file():members['evidence/pixel_prefix/'+name]=data
    for panel in ('plan_native_long','plan_native_new'):
        audit=study/panel/'pairing.json'
        if audit.is_file():members['evidence/'+panel+'/pairing.json']=audit
    for p in (source/'build_figures.py',source/'architecture.py',source/'clock_controls.py',source/'fork_viewer.py',source/'fork_viewer.html',source/'render.py',source/'foundation_studies.py',source/'research_brief.py',source/'research_brief.html',source/'strong_replays.py',source/'strong_replays.html',source/'proposal.py',source/'proposal.tex'):
        members['source/'+p.name]=p
    for folder in ('motor-studies','paired-cameras','fast-camera','motor-noise','expected-plans'):
        for p in (out/folder).glob('*'):
            if p.suffix in ('.html','.js','.pdf','.json'):members[folder+'/'+p.name]=p
    for rel in ('foundation_clock/placement.json','foundation_scale/placement.json','predictive_token/placement.json','foundation_scale/heads/test.json','foundation_scale/heads/lock.json','foundation_scale/protocol.json','foundation_scale/native_scaling.json','foundation_scale/native_scaling_audit.json','foundation_scale/shared_plan_parity.json','plan_native_new/comparison.json','plan_native_long/comparison.json','full_transfer/combined.json','full_transfer/protocol.json','full_transfer/outcomes.json','full_transfer/language_parity.json',
                'predictive_token/heads/test.json','predictive_token/heads/prefix_audit.json','foundation_clock/heads/prefix_audit.json','plan_horizon/test.json','plan_horizon/protocol.json','plan_horizon/lock.json','predictive_token/heads/lock.json','predictive_token/pretrain.json','predictive_token/outcomes.json'):
        if (study/rel).is_file():members['evidence/'+rel]=study/rel
    for rel in ('inertia_multiview/plan.json','inertia_multiview/freeze.json','inertia_multiview/probe_freeze.json','geometry_distill/freeze.json','geometry_distill/results/summary.json','geometry_distill/decision_distillation.pdf'):
        if (archive/rel).is_file():members['evidence/'+rel]=archive/rel
    for name in ('registration.json','crossed_registration.json','results.json','crossed_results.json'):
        f=archive/'foundation_redraw'/name
        if f.exists():members['evidence/foundation_redraw/'+name]=f
    for name in ('registration.json','precision_receipt.json','heads/lock.json','results.json'):
        f=archive/'expected_replacement'/name
        if f.exists():members['evidence/expected_replacement/'+name]=f
    for name in ('static_cadence/protocol.json','static_cadence/reference.json','static_cadence/results.json',
                 'shared_prefix/protocol.json','shared_prefix/selection.json','shared_prefix/results.json','contact_forks/query_audit/model_replay.json','contact_forks/prefix_audit.json','contact_forks/logs/wrist-stops.tsv'):
        if (study/name).exists():members['evidence/'+name]=study/name
    pilot=base/'foundation/analysis/common_prefix_audit.json'
    if pilot.is_file():members['evidence/multichunk/foundation/analysis/common_prefix_audit.json']=pilot
    donor=base/'foundation/donor_clock/prefix_audit.json'
    if donor.is_file():members['evidence/multichunk/foundation/donor_clock/prefix_audit.json']=donor
    five=base/'foundation/reference5/prefix_audit.json'
    if five.is_file():members['evidence/multichunk/foundation/reference5/prefix_audit.json']=five
    grasp=archive/'grasp_branch'
    for path in [grasp/'scores'/f'inertia_{kind}_both_test.jsonl' for kind in ('geometry','detached','value')]+[
            grasp/'fresh-vision/evaluation/native_outcomes.jsonl',grasp/'fresh-vision/evaluation/analysis/paired_trials.jsonl',
            grasp/'fresh-vision/evaluation/analysis/outcomes.json',grasp/'fresh-vision/evaluation/provenance.json']:
        members['evidence/grasp/'+path.name]=path
    if (out/'transfer-traces.jsonl').exists():
        members['evidence/full_transfer/traces.jsonl']=out/'transfer-traces.jsonl'
        members['evidence/full_transfer/control_audit.json']=out/'transfer-control-audit.json'
    for p in (source/'transfer_evidence.py',source/'transfer_evidence.html',source/'short_paper.py',source/'short_paper.tex'):
        members['source/'+p.name]=p
    for name in ('freeze.json','decisions.jsonl'):
        members['evidence/grasp/'+name]=grasp/'evaluation/lock'/name
    members['verify_evidence.py']=source/'verify_evidence.py'
    dest=out/'research-packet.zip';tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        checks={}
        for name,p in sorted(members.items()):
            data=p.read_bytes();z.writestr(name,data);checks[name]=hashlib.sha256(data).hexdigest()
        z.writestr('checksums.json',json.dumps(checks,indent=2,sort_keys=True))
    tmp.replace(dest)
