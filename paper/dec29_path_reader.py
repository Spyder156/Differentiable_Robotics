"""Build a local, offline research reader from complete cohort summaries and native camera records."""
import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = ('fixed', 'direct', 'geometry')
H = html.escape

def load(root, rel):
    path = root / rel
    return json.loads(path.read_text()) if path.is_file() else None

def link(path, title):
    return f'<a href="{H(path)}">{H(title)}</a>'

def cell(text):
    return '<td>' + H(str(text)) + '</td>'

def figure_data(root):
    covers = {}
    examples = []
    for file in sorted((root / 'dec29_path_demo/native').glob('10_*_full_*_clean.npz')):
        with np.load(file, allow_pickle=False) as f:
            solves = [bool(f[k+'_success']) for k in KINDS]
            if solves[2] and not solves[1]:
                tag = 'Geometry alone vs. direct'
            elif solves[1] and not solves[2]:
                tag = 'Direct alone vs. geometry'
            elif solves[2]:
                tag = 'Shared success'
            else:
                tag = 'Shared failure'
            if tag in covers:
                continue
            covers[tag] = file.name
            rows = []
            for kind in KINDS:
                frames = []
                for im in f[kind+'_rgbs']:
                    out = io.BytesIO()
                    Image.fromarray(im).save(out,format='PNG')
                    frames.append('data:image/png;base64,'+base64.b64encode(out.getvalue()).decode())
                rows.append(dict(method=kind, success=bool(f[kind+'_success']), times=f[kind+'_times'].tolist(),
                                 cuts=f[kind+'_cuts'].tolist(), frames=frames))
            examples.append(dict(title='INERTIA motor · '+tag, case=file.stem, rows=rows))
        if len(covers)==4:
            break
    released=root/'dec29_path_clock'
    verified=load(root,'dec29_path_clock/summary.json')
    if verified:
        patterns=set()
        for rec in verified['records']:
            arms=rec['arms'];flags=(bool(arms['geometry']['solved']),bool(arms['direct']['solved']))
            if flags in patterns:continue
            patterns.add(flags)
            tag={(True,True):'shared success',(False,False):'shared failure',(True,False):'geometry alone vs. direct',(False,True):'direct alone vs. geometry'}[flags]
            rows=[]
            for mode in ('fixed6','direct','geometry'):
                source=released/'live'/(rec['key']+'_'+rec['condition']+'_'+mode+'.npz')
                with np.load(source) as f:
                    frames=[]
                    for im in f['rgb']:
                        out=io.BytesIO();Image.fromarray(im).save(out,format='JPEG',quality=86)
                        frames.append('data:image/jpeg;base64,'+base64.b64encode(out.getvalue()).decode())
                    rows.append(dict(method=mode,success=bool(f['success']),times=f['ticks'].tolist(),cuts=f['cuts'].tolist(),frames=frames))
                    instruction=str(f['instruction'])
            examples.append(dict(title='Released π0.5 motor · '+tag,case=instruction+' · '+rec['key']+' · '+rec['condition'],rows=rows))
    return examples

def build(root):
    sections = []
    evidence = []
    def panel(title, text, inner):
        sections.append('<section><h2>'+H(title)+'</h2><p>'+H(text)+'</p>'+inner+'</section>')
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+H(k)+'</th>' for k in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell(x) for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
    def cohort(panel, label, arms, key='solves', den='n'):
        row=[label]
        for k in KINDS:
            n=arms[k][den]; value=arms[k][key]
            row.append(f'{value} / {n}')
            evidence.append([panel,label,k,'native successes',value,n])
        return row
    if (root/'dec29_joint_pixels/pipeline.svg').is_file():
        panel('The full-space policy', 'The example frame and feature grid come from the same held-out episode. The main geometric policy measures the turn after mixing goal, vision and robot history.',
              '<a href="dec29_joint_pixels/pipeline.pdf"><img style="width:100%;height:auto" src="dec29_joint_pixels/pipeline.svg" alt="Full-space perception, mixer, geometric clock, ordered commands and their training signal"></a><p>'+link('dec29_joint_pixels/features.html','Scrub the actual frozen and jointly trained camera outputs')+'</p>')
    joint=load(root,'dec29_joint_pixels/summary.json')
    actor=load(root,'dec29_path_actor/summary.json')
    if joint and actor:
        scores=joint['arms'];delta=joint['comparisons']['joint_geometry__minus__joint_fixed'];lo,hi=delta['interval']
        a=actor['groups']['familiar']['total'];b=actor['groups']['heldout']['total']
        panel('What the experiments establish',
              'A useful ordered token, a useful camera update and a transferable rule for renewing the token are three separate claims.',
              '<p class="ok"><strong>Ordered content matters.</strong> Executing a fresh token solved '
              +f"{a['geometry']['goals']}/{a['geometry']['total']} familiar starts; reusing the previous token solved {a['geometry_previous']['goals']}/{a['geometry_previous']['total']}."
              +'</p><p class="ok"><strong>Small breakthrough in joint training.</strong> On held-out demonstrations, giving the camera downstream gradients changed geometric action error from '
              +f"{scores['frozen_geometry']['mean']:.4f} to {scores['joint_geometry']['mean']:.4f}. Geometry also beat jointly trained fixed timing by {abs(delta['mean']):.4f} [paired difference {lo:+.4f}, {hi:+.4f}]."
              +'</p><p class="mid"><strong>The direct gate remains competitive.</strong> Its joint-camera prediction error was '
              +f"{scores['joint_direct']['mean']:.4f}, compared with {scores['joint_geometry']['mean']:.4f} for geometry."
              +'</p><p class="loss"><strong>Unseen native manipulation remains the harder test.</strong> On the first three held-out ACT instructions, all clocks and the parent solved '
              +f"{b['geometry']['goals']}/{b['geometry']['total']}. The larger paired study evaluates twelve withheld instructions.</p>")
    transfer=load(root,'dec29_path_actor/transfer/summary.json')
    native_joint=load(root,'dec29_joint_deployment/native_results.json')
    if transfer and native_joint:
        t=transfer['groups'];f=t['familiar']['clean']['total'];u=t['withheld']['clean']['total']
        panel('The transfer result',
              f"Across twelve withheld instructions, fixed, direct, geometric and parent ACT each solved 0/{u['full_geometry']['n']} clean runs and 0/{u['full_geometry']['n']} disturbed runs. In the same expansion on familiar tasks, full-data geometry solved {f['full_geometry']['goals']}/{f['full_geometry']['n']} clean runs, compared with {f['full_direct']['goals']} direct and {f['full_fixed']['goals']} fixed. The parent also scored zero on transfer, limiting what this endpoint can identify about timing.",
              '<p class="loss"><strong>Motor failure in the separate joint-camera study.</strong> Among 360 held-out executions across its six variants, 356 never changed their gripper command sign. The physical tests do not yet establish a transferable geometric timing advantage.</p><p>'+link('dec29_path_actor/transfer/index.html','Replay the complete transfer comparison')+' · '+link('dec29_joint_deployment/index.html','Inspect the joint camera and gripper runs')+'</p>')
    o=load(root,'dec29_path_demo/offline_results.json')
    if o:
        rows=[]
        for regime,desc in [('full','30 source tasks'),('quarter','8 source tasks')]:
            a=o['results'][regime]
            scores=[a['arms'][m]['error']['mean'] for m in KINDS]
            rows.append([desc,*[f'{v:.4f}' for v in scores],*[f"{a['comparisons'][m]['mean']:+.4f} [{a['comparisons'][m]['interval'][0]:+.4f}, {a['comparisons'][m]['interval'][1]:+.4f}]" for m in ('fixed','direct')]])
            for m,v in zip(KINDS,scores):
                evidence.append(['Ordered imitation',desc,m,'mean standardized action error',v,''])
        panel('Predicting all the commands inside a chunk',
              '379 demonstrations from ten held-out LIBERO tasks. Four windows per episode, three training seeds. Lower error is better. Differences use paired task-level 95% bootstrap intervals.',
              table(['Training','Fixed','Direct','Geometry','Geometry − fixed','Geometry − direct'],rows)+
              '<p>'+link('dec29_path_demo/offline_results.json','All seeds, tasks and token interventions')+'</p>')
    condensed=[]
    for parent,folder in [('12-tick parent','conditioned'),('Duration-covered parent','coverage_readers')]:
        d=root/'dec29_path_demo'/folder
        if len(list(d.glob('*.npz')))!=6:continue
        values={k:[] for k in (*KINDS,'oracle')}
        for seed in (11,22,33):
            for k in ('direct','geometry'):
                with np.load(d/f'{k}_{seed}.npz') as f:
                    cost=f['cost']; index=f['index'][:,2]; err=f['error']
                    def balanced(a):return np.mean([a[index==t].mean() for t in np.unique(index)])
                    values[k].append(balanced(err))
                    if k=='direct':
                        values['fixed'].append(balanced(cost[:,6]))
                        values['oracle'].append(balanced(cost.min(axis=1)))
        condensed.append([parent,*[f'{np.mean(values[k]):.4f}' for k in (*KINDS,'oracle')]])
    if len(condensed)==2:
        paths={k:{} for k in ('conditioned','coverage_readers')}
        for folder,pack in paths.items():
            for kind in ('geometry','direct'):
                case=[];ref=[]
                for fpath in sorted((root/'dec29_path_demo'/folder).glob(kind+'_*.npz')):
                    with np.load(fpath) as f:
                        ref.append(f['cost'][:,6]);case.append(f['error']);idx=f['index'][:,2]
                pack[kind]=np.mean(case,0);pack['fixed']=np.mean(ref,0)
        from sys import path as syspath
        syspath.insert(0,str(Path(__file__).resolve().parents[1]/'sim/dec29_path_demo'))
        from report import cluster
        def paired_line(a,b):
            p=cluster(a-b,idx);lo,hi=p['interval']
            return f"{p['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        early=paths['conditioned'];covered=paths['coverage_readers']
        xrows=[['Coverage training, clock held fixed',paired_line(covered['fixed'],early['fixed'])],
               ['Geometry minus direct, 12-tick motor',paired_line(early['geometry'],early['direct'])],
               ['Geometry minus direct, duration-covered motor',paired_line(covered['geometry'],covered['direct'])]]
        panel('Duration coverage changes the comparison',
              'Training the motor across every legal duration also improves the fixed-clock control. A timing advantage requires comparing readers on that same motor. Negative differences below indicate lower held-out action error.',
              table(['Paired difference','Difference [95% task interval]'],xrows))
    if condensed:
        panel('Does the motor know how to use a longer token?',
              'The three clocks share one frozen motor per seed. A fixed-duration parent directly trains its first twelve commands. A duration-covered parent trains all eighteen across all legal split times. Hindsight chooses the best split using the recorded future and measures the remaining opportunity. Lower error is better.',
              table(['Shared motor','Fixed','Direct','Geometry','Hindsight'],condensed))
    for file,title in [('native_results.json','Executing the trained INERTIA policy'),('conditioned_native_results.json','Changing only the clock on the fixed-duration motor'),('coverage_native_results.json','Changing only the clock on the duration-covered motor')]:
        p=load(root,'dec29_path_demo/'+file)
        if not p:continue
        rows=[]
        for label,rec in p['results'].items():
            if 'token' in label or label.endswith(('_all','_i7')):continue
            arms=rec.get('outcomes') or {k:dict(solves=n,n=rec['n']) for k,n in rec['counts'].items()}
            rows.append(cohort(title,label,arms))
        panel(title,'Official LIBERO successes over matched native starts. Clean and disturbed deployment are reported independently. Each complete 24-control window receives exactly two plans.',
              table(['Test group','Fixed','Direct','Geometry'],rows)+'<p>'+link('dec29_path_demo/'+file,'Task-paired outcomes and directional differences')+'</p>')
    p=load(root,'dec29_path_actor/summary.json')
    if p:
        rows=[cohort('ACT policy',g,p['groups'][g]['total'],'goals','total') for g in ('familiar','heldout')]
        panel('Executing the ACT-based path policy','Each 140-value token represents 20 ordered seven-axis commands. The controller also observes current gripper and visual feedback. Clock variants have the same number of plans per complete block.',table(['Test group','Fixed','Direct','Geometry'],rows)+'<p>'+link('dec29_path_actor/index.html','Inspect camera, full-state turn and executed commands')+'</p>')
    p=load(root,'dec29_path_clock/summary.json')
    if p:
        rows=[]
        for group,data in p['native'].items():
            t=data['totals']
            rows.extend([[group,k,arm['solved'],arm['n'],arm['calls']] for k,arm in t.items()])
            for k,arm in t.items():evidence.append(['Released π0.5 motor',group,k,'native successes',arm['solved'],arm['n']])
        panel('Changing the clock on released π0.5','All four methods issue sequences from the same released motor. The geometry reader uses all 2,304 contextual coordinates. All readers receive two calls per complete twelve-control block.',table(['Condition','Reader','Solves','Runs','Plan calls'],rows)+'<p>'+link('dec29_path_clock/summary.json','Matched starts, ordered-command reconstruction and task uncertainty')+'</p>')
    eff=load(root,'dec29-clock-efficiency.json')
    if eff:
        rows=[]
        for k in ('fixed6','direct','geo'):
            r=eff['none_'+k+'_controls'];q=eff['none_'+k+'_calls']
            rows.append([k,r['matched_solved'],f"{r['mean']:+.1f} [{r['interval'][0]:+.1f}, {r['interval'][1]:+.1f}]",
                         f"{q['mean']:+.1f} [{q['interval'][0]:+.1f}, {q['interval'][1]:+.1f}]"])
        panel('Time to complete clean tasks on the released motor',
              'Exploratory paired efficiency comparison. Geometry, direct and fixed each solved all 24 clean starts. The GeoAAC comparison covers the 23 starts both methods solved. Negative values mean the geometric clock used fewer controls or plan requests.',
              table(['Reference','Matched solves','Geometry − reference controls','Geometry − reference calls'],rows)+'<p>'+link('dec29-clock-efficiency.json','Task-level effects and paired intervals')+'</p>')
    p=load(root,'dec29_path_recovery/results.json')
    if p:
        rows=[]
        for group,arms in p['policies'].items():
            for k in ('alternating_fixed5','full_direct_ensemble','full_full_tangent_ensemble','full_forecast_direct_ensemble','full_forecast_tangent_ensemble'):
                arm=arms[k];rows.append([group,k,arm['placed']]);evidence.append(['Placement recovery',group,k,'native placements',arm['placed'],''])
        panel('Can actual placement teach when to retry?','Each physical prefix has measured continuations and four retry times. A shared feedback primitive carries out the selected branch. The motor has access to simulator grasp and plate information. This test isolates the timing decision.',table(['Cohort','Decision rule','Placed'],rows)+'<p>'+link('dec29_path_recovery/results.json','All policies, number of retries and timing sensitivity')+'</p>')
    p=load(root,'dec29_path_actor/transfer/summary.json')
    if p:
        rows=[]
        for name in ('familiar','withheld10','unseen90','withheld'):
            for stress in ('clean','pulse'):
                rec=p['groups'][name][stress]
                for regime in ('quarter','half','full'):
                    arms={k:rec['total'][regime+'_'+k] for k in KINDS}
                    rows.append(cohort('ACT transfer',name+' · '+stress+' · '+regime,arms,'goals','n'))
        panel('Does training on more source tasks help the ACT policy transfer?',
              'Continued training uses 8, 15 or 30 source tasks. All fits share a warm motor that had seen all 30. The withheld panel comprises ten LIBERO-10 tasks and two LIBERO-90 tasks. Each clock sees the same starts and disturbances within its group.',
              table(['Cohort · condition · source data','Fixed','Direct','Geometry'],rows)+'<p>'+link('dec29_path_actor/transfer/index.html','Paired gains, losses, progress and camera footage')+'</p>')
    for single in (False,True):
        path='dec29_ordered_paths/'+('single_token/' if single else '')
        p=load(root,path+'scores.json')
        if p:
            arms=p['arms']['matched'];rows=[]
            names=('geometry_token','direct_token','static_token','codec_ceiling','geometry_token_swapped') if single else ('ordered_geometry','ordered_direct','fixed_direct','geometry_endpoint','geometry_swapped','measured_reference')
            for k in names:
                ar=arms[k];n=ar['hand_rmse_mm']['n']
                rows.append([k,f"{ar['hand_rmse_mm']['mean']:.2f}",f"{ar['own_preference_margin_mm']['mean']:+.2f}",f"{int(ar['whole_hit']['total'])} / {n}"])
                evidence.append(['Single route token' if single else 'Dense route', 'Endpoint matched',k,'Hand RMSE (mm)',ar['hand_rmse_mm']['mean'],n])
            panel('Executing one token for the whole route' if single else 'Following different routes to the same endpoint',
                  'The robot receives two orders with matched destinations and different middle movements. We compare its whole physical hand trajectory with both demonstrated paths. A positive preference margin means the hand moved closer to the intended order. These are controlled motion tests in LIBERO scenes.',
                  table(['Method','Hand error (mm) ↓','Own-route margin (mm) ↑','Whole-route hits ↑'],rows)+'<p>'+link(path+'index.html','Replay both orders and their controls')+'</p>')
    p=load(root,'dec29_joint_pixels/summary.json')
    if p:
        rows=[]
        for phase in ('frozen','joint'):
            for k in KINDS:
                key=phase+'_'+k;score=p['arms'][key];r=p['ranks'][key]
                rows.append([phase,k,f"{score['mean']:.4f}",f"{r['visual']['top_three_share']:.1%}",f"{r['mixed']['participation_rank']:.1f}"])
                evidence.append(['Joint vision',phase,k,'mean standardized action error',score['mean'],''])
        panel('Can the action loss improve the camera itself?',
              'Matched continued training from the same duration-covered motor. The joint version updates the final DINO transformer block and both INERTIA output heads. Each measured turn uses all 2,304 coordinates. Principal-component shares below are retrospective diagnostics of temporal changes.',
              table(['Camera','Clock','Held-out error ↓','Visual turn variance in top 3','Mixed turn participation rank'],rows)+'<p>'+link('dec29_joint_pixels/summary.json','Paired camera and timing comparisons')+'</p>')
    p=load(root,'dec29_joint_deployment/native_results.json')
    if p:
        rows=[]
        for group,methods in p['cohorts'].items():
            for phase in ('joint','frozen'):
                arms={k:methods[phase+'_'+k] for k in KINDS}
                rows.append(cohort('Native joint camera',group+' · '+phase,arms,'success','total'))
        panel('Does joint visual training complete more tasks?',
              'All 18 independently fitted policies ran on matched physical starts. Six source instructions and ten withheld instructions each have two starts. The terminal benchmark uses actual LIBERO success.',
              table(['Cohort · camera','Fixed','Direct','Geometry'],rows)+'<p>'+link('dec29_joint_deployment/index.html','Open native films and controller parity checks')+'</p>')
    p=load(root,'dec29_corrective_actor/scores.json')
    if p:
        rows=[]
        for group in ('familiar','withheld'):
            for phase in ('expert','corrective'):
                methods=p['results'][group+'_all'];arms={k:dict(solves=int(methods[phase+'_'+k]['total']),n=methods[phase+'_'+k]['n']) for k in KINDS}
                rows.append(cohort('Corrective imitation',group+' · '+phase,arms))
        panel('Can expert correction on student-visited states repair the motor?',
              'Source training uses matched label counts from either expert trajectories or trajectories that include student control and expert recovery. Every policy is tested on its own actions. The teacher and cold student are also physically evaluated on every start. The table counts fit–start pairs.',
              table(['Cohort · training data','Fixed','Direct','Geometry'],rows)+'<p>'+link('dec29_corrective_actor/index.html','Inspect the corrective trajectories and expert reference')+'</p>')
    p=load(root,'dec29_joint_pixels/action_history_strict.json')
    if p:
        chosen=p['results']['joint_geometry'];rows=[]
        for name,label in [('teacher','Recorded arm and gripper'),('gripper_self','Own gripper command only'),('arm_self','Own arm command only'),('self','Own arm and gripper commands')]:
            r=chosen[name];rows.append([label,f"{r['error']['mean']:.4f}",f"{r['grip_mismatch']['mean']:.1%}",f"{r['correct_at_transition']:.1%}"])
        panel('Why good action forecasts can fail in deployment',
              'On the same 180 held-out windows, the camera image, gripper measurement, and robot pose stay exactly as recorded. Only the previous command fed into the mixer changes. The robot generates all subsequent commands itself. Exact gripper timing is evaluated on 72 distinct recorded sign transitions.',
              table(['What enters the previous-command channel','Action error ↓','Gripper sign error ↓','Exact transition hit ↑'],rows)+
              '<p>A large change with expert sensor observations still held fixed localizes a dependence on the command history. Physical feedback can further change the result during an actual rollout. '+link('dec29_joint_pixels/action_history_strict.json','Source, parity and all controls')+'</p>')
    p=load(root,'dec29_command_feedback/offline.json')
    if p:
        rows=[]
        for k in KINDS:
            a=p['arms']['teacher_'+k];b=p['arms']['self_'+k];d=p['training_difference'][k]
            rows.append([k,f"{a['self_error']['mean']:.4f}",f"{b['self_error']['mean']:.4f}",f"{d['mean']:+.4f} [{d['interval'][0]:+.4f}, {d['interval'][1]:+.4f}]"])
        panel('Training with the preceding commands the robot will actually issue',
              'Both training arms optimize every action inside every legal token. For self-history training each hypothetical cut produces its own subsequent command history. Both arms select weights on the same source validation criterion. Errors here use the previously inspected held-out windows and self-feedback.',
              table(['Clock','Trained on recorded history','Trained on own history','Paired change [95% task interval]'],rows)+'<p>'+link('dec29_command_feedback/offline.json','All training contrasts and exact transition recalls')+'</p>')
    p=load(root,'dec29_command_feedback/native_results.json')
    if p:
        rows=[]
        for name,rec in p['cohorts'].items():
            for mode in ('teacher','self'):
                arms={k:rec['arms'][mode+'_'+k] for k in KINDS}
                rows.append(cohort('Self-history training',name+' · '+mode,arms,'solved','n'))
        panel('Does self-history training recover native success?',
              'A prospective native comparison on new starts, with matched motors and plan budgets. The gripper and arm state come directly from the simulator.',
              table(['Cohort · training history','Fixed','Direct','Geometry'],rows)+'<p>'+link('dec29_command_feedback/native_results.json','Matched reset receipts and task-level differences')+'</p>')
    p=load(root,'dec29_path_recovery/credit_audit.json')
    if p:
        rec=p['models']['full_full_tangent_11']
        panel('Does placement give the mixer credit for a boundary?',
              'With the forecast and regression losses disabled, the expected physical placement reward still reaches the recurrent mixer. This audit uses source states and makes zero parameter updates.',
              table(['Test','Result'],[['Retry opportunities with nonzero score gradient',sum(v>0 for v in rec['stage_score_abs_grad'])],['Recurrent weight gradient norm',f"{rec['mixer_recurrence_grad']:.6f}"],['Oriented coordinate pairs with gradient',rec['nonzero_pair_gradient_coordinates']]])+'<p>'+link('dec29_path_recovery/credit_audit.json','All 30 fitted checkpoints')+'</p>')
    if (root/'dec29_path_actor/figures/architecture.svg').is_file():
        panel('The ACT implementation, from camera to motor',
              'The control policy issues one ordered token, executes its commands with fresh feedback and renews within the allowed budget.',
              '<a href="dec29_path_actor/figures/architecture.pdf"><img style="width:100%;height:auto" src="dec29_path_actor/figures/architecture.svg" alt="ACT policy and ordered token training architecture"></a>')
    gallery=figure_data(root)
    if gallery:
        panel('Matched native camera replays','Within each motor, this shows the first completed example of each geometry/direct outcome pattern in the archived roster. The slider uses actual control ticks. A completed episode holds its final frame.', '<select id="case" aria-label="Outcome pattern"></select> <span id="caseName"></span><div id="films"></div><label>Control tick <output id="tickN"></output><input id="tick" type="range" min="0" value="0"></label>')
    others=[('dec29_joint_deployment/index.html','Closed-loop joint camera deployment'),('dec29_corrective_actor/index.html','Teacher correction from student-visited states'),('dec29_joint_pixels/features.html','Frozen and jointly trained INERTIA feature images'),('dec29_ordered_paths/index.html','Opposite routes with the same endpoint'),('dec29_ordered_paths/single_token/index.html','One token for an entire physical route'),('dec29_path_actor/index.html','ACT policy and clock controls'),('dec29_path_actor/transfer/index.html','ACT generalization, disturbances and token swaps'),('dec29_path_recovery/index.html','Native placement and retry choices')]
    links=''.join('<li>'+link(path,title)+'</li>' for path,title in others if (root/path).is_file())
    if links:panel('Independent native experiments','Open an experiment to inspect its protocol, physical trajectories and controls. Each page works locally.', '<ul>'+links+'</ul>')
    body=(Path(__file__).with_suffix('.html.in')).read_text().replace('<!--SECTIONS-->',''.join(sections)).replace('/*REPLAYS*/',json.dumps(gallery,separators=(',',':')))
    verification=load(root,'dec29-verification.json')
    receipt=''
    if verification:
        receipt=' · '+link('dec29-verification.json',f"{verification['whole_task_evaluations']:,} whole-task evaluations and {verification['controlled_routes_and_branch_executions']:,} controlled physical executions")
    body=body.replace('<!--RECEIPT-->',receipt)
    dest=root/'dec29-study.html';tmp=dest.with_suffix('.part');tmp.write_text(body);tmp.replace(dest)
    with (root/'dec29-benchmarks.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['experiment','cohort','method','metric','value','denominator']);wr.writerows(evidence)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);build(p.parse_args().archive)
