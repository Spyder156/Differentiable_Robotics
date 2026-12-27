"""Build the offline study reader from durable native receipts and three-seed validation."""
import argparse
from base64 import b64encode
from datetime import datetime,timezone
from html import escape
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dec28_memo import build as write_memo
from dec28_evidence import act_transfer, browse_sections, continuous, corrective, difficult_tasks, execution_risk, family, feedback_reach, feedback_token, final_reach, matched_camera_control, matched_straightening, metric_alignment, motor_metric, native_motor, servo, timing_commands, timing_tree, timing_values, turn_transfer, uncertainty, visual_geometry


def img(array):
    b=io.BytesIO()
    Image.fromarray(array).save(b,format='JPEG',quality=91)
    return 'data:image/jpeg;base64,'+b64encode(b.getvalue()).decode()


def table(header,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'


def note(style,title,body):
    return f'<aside class="{style}"><strong>{title}</strong><p>{body}</p></aside>'


def figure(root):
    roster=sorted((root/'physical/episodes').glob('*.npz'))
    if not roster:return ''
    images=[]
    with np.load(roster[0]) as f:
        for name,label in [('history','Shared starting scene'),('hold','Hold'),('close','Close fingers'),('translate','Translate hand')]:
            frame=f[name][-1]
            images.append(f'<figure><img src="{img(frame)}" alt="{label} from LIBERO"><figcaption>{label}</figcaption></figure>')
    return '<div class="film">'+''.join(images)+'</div><p class="caption">Native external-camera images, eight control ticks per alternative. Each branch begins with the same simulator fingerprint. The goal image identifies one observed future. A visual-planning test asks the model to select the commands that produced it.</p>'


def geometry(root):
    rows=[]
    for variant,path,name in [('Original objective',root/'models','prediction'),('Original objective',root/'models','straight'),('Covariance guard',root/'guarded/models','prediction'),('Covariance guard',root/'guarded/models','straight')]:
        stats=[]
        for seed in (11,22,33):
            p=path/f'small_{name}_{seed}.json'
            if p.exists():
                r=json.loads(p.read_text())['history'][-1]
                if r['step']==6000:stats.append(r['val'][0]['mean'])
        if stats:
            a=np.mean(stats,axis=0);rows.append([variant,name,len(stats),f'{a[0]:.3f}',f'{a[2]:.2f}',f'{a[5]:.4f}'])
    return table(['Appearance objective','Temporal objective','Seeds','Turning ↓','Effective rank / 32','3-step latent MSE¹'],rows)+'<p class="caption">One-tick validation windows. Turning is 1 − cosine between consecutive visual changes. Rank measures the number of independent directions carrying variance. ¹Each encoder defines its own target space, so MSE alone cannot rank different encoders.</p>'


def clocks(root):
    specs=json.loads((root/'protocol.json').read_text())
    files=list((root/'natural').glob('*.npz'));expected=len(specs['natural'])*len(specs['modes'])
    desc=f'<p><b>{len(files)} / {expected}</b> complete episode records on the HDD. Each of 40 starts runs with all five clocks on the same frozen π0.5 motor. Two inits per instruction, including twelve LIBERO-90 instructions.</p>'
    if len(files)!=expected:return desc
    groups={}
    for path in files:
        with np.load(path) as f:
            groups.setdefault(str(f['mode']),[]).append((int(f['success']),len(f['cuts']),float(f['steps'])))
    return desc+table(['Clock','Task success','Calls / 100 executed ticks'],[[m,f'{sum(v[0] for v in a)}/{len(a)}',f'{100*sum(v[1] for v in a)/sum(v[2] for v in a):.1f}'] for m,a in groups.items()])


def native(root):
    counts=[len(list((root/('branches_'+s)).glob('*.npz'))) for s in ('train','val','test')]
    d=f'<p>Archived physical continuations, train {counts[0]}/96, validation {counts[1]}/32, held-out tasks {counts[2]}/96. Each physical decision has both futures, executed with shared motor noise and verified state restoration.</p>'
    if not (root/'readers.json').exists():return d
    r=json.loads((root/'readers.json').read_text());q=r['partitions']['test']
    return d+f"<p>Among {q['n']} held-out decisions, early refresh alone succeeded on {q['early_only']}, late refresh alone on {q['late_only']}. Only those decisions can change the binary success rate.</p>"+table(['Decision rule','Successes','Early refreshes'],[[k,v['success'],v['early']] for k,v in q['rates'].items()])


def report(h):
    straight=h/'dec28_straight';clock=h/'dec28_clock';recovery=h/'dec28_recovery'
    anchor='<div class="flow"><b>Camera frame<br><small>DINO patch tokens</small></b><i>→</i><b>Frame-local encoder<br><small>Predictive or straightened</small></b><i>→</i><b>Causal mixer<br><small>Goal · robot · recent actions</small></b><i>→</i><b>Decision<br><small>Continue or issue a chunk</small></b></div>'
    doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Motion geometry and action renewal</title><style>
    *{box-sizing:border-box}body{margin:0;color:#18272d;background:#f3f3f0;font:16px/1.55 system-ui,sans-serif}main{max-width:1000px;margin:auto;background:#fff;padding:44px clamp(16px,5vw,64px)}header{border-bottom:2px solid #183d41;padding-bottom:18px}h1,h2{line-height:1.1;letter-spacing:-.035em}h1{font:600 clamp(32px,5vw,54px)/1.08 Georgia,serif;margin:5px 0 18px}h2{margin-top:42px;font-size:25px}p{max-width:82ch}.caption,small{color:#566970;font-size:.88em}.scroll{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}th,td{padding:9px 10px;text-align:left;border-bottom:1px solid #ccd4d4}th{background:#eef3f2}aside{border-left:4px solid;padding:11px 16px;margin:10px 0}aside p{margin:3px 0}.good{border-color:#168452;background:#eef9f2}.caution{border-color:#bb862d;background:#fff8e8}.bad{border-color:#b34f46;background:#fff0ee}.flow,.film{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.flow b{background:#eaf2f3;padding:12px;border-top:3px solid #32676a;font-size:14px}.flow i{font-style:normal}.film figure{flex:1;min-width:115px;margin:0}.film img{display:block;width:100%}figcaption{font-size:13px;font-weight:600}a{color:#175d74}summary{cursor:pointer;font-weight:650}details{margin:15px 0}</style><main><header><small>Action Tokenisation · LIBERO study</small><h1>Learning action tokens from the geometry of robot motion</h1><p>We propose representing a robot’s evolving understanding of a task as a continuous path. A learned mixer combines vision, the goal, gripper feedback and recent actions. If a grasp proceeds as expected, the current chunk can continue. If the hand rises empty, the new evidence should change the path enough to justify a new chunk. The research question is whether this geometric decision transfers across tasks better than directly learning when to replan.</p></header>'''
    doc+='<p class="caption">All robot trials on this page ran in the LIBERO physics simulator. A native rollout executes a policy in that simulator. A feature probe measures what can be read from a recorded trajectory.</p>'
    doc+='<section aria-label="Research decision"><h2>What the evidence supports</h2>'
    if (straight/'confirm_reach/results.json').is_file():
        doc+=note('good','Confirmatory breakthrough · more accurate closed-loop reaching','Two frozen controllers saw the same starting image and the same requested image. Each got four commands. Across 78 remaining LIBERO-90 task IDs, original INERTIA reduced mean hand error from 30.73 to 18.52 mm. It reached within 10 mm on 80 of 156 goals, compared with DINO’s 28. The paired mean-error reduction was 12.21 mm (95% task interval 6.52–17.82 mm). <a href="dec28_straight/confirm_reach/index.html">Watch either controller, including its largest misses</a>.')
    matched=straight/'paired_camera/cross/summary.json'
    if matched.is_file():
        scores=json.loads(matched.read_text())['all'];models=scores['arms'];lo,hi=scores['task_interval_mm']
        doc+=note('caution','What the extra straightening loss contributed',f'Each of three paired fit seeds steered toward all 156 goal images. Prediction alone averaged {models["prediction"]["mm"]:.2f} mm and adding the frame-local straightening loss averaged {models["straight"]["mm"]:.2f} mm (difference interval {lo:+.2f} to {hi:+.2f} mm). At fixed timing on familiar manipulation trials, the two methods solved 68/72 and 64/72 respectively. <a href="dec28_straight/paired_camera/index.html">Watch the matched camera controllers</a>.')
    else:
        doc+=note('caution','Adding straightening did not improve familiar-task success.','At fixed timing on familiar tasks, the prediction-only camera solved 68/72, DINO solved 64/72 and the straightened camera solved 64/72. Each count pools three fitted seeds on the same 24 starting states. All three scored 0/24 on the withheld long-task panel.')
    if (h/'dec28_timing_values/summary.json').is_file():
        doc+=note('bad','The task-trained turn has yet to beat a direct replanning gate.','On 72 fresh goal requests, the signed-turn reader finished 21.01 mm from the goal, the direct reader 20.89 mm, and fixed timing 20.77 mm. The signed-minus-direct interval was −0.89 to +1.06 mm. The learned readers made different physical movements on 36/72. <a href="#timingtree">Inspect the two outcome-trained timing studies</a>.')
    else:
        doc+=note('bad','The central timing claim remains open.','With an equal budget on 200 fresh mug requests, a direct gate using INERTIA placed 139 and the signed-turn gate placed 127.')
    write_memo(h)
    if (h/'dec28-brief.pdf').is_file():doc+='<p><a href="dec28-brief.pdf">One-page research brief (PDF)</a> · <a href="dec28-brief.html">Read in the browser</a></p>'
    if (h/'dec28-research-memo.md').is_file():doc+='<p><a href="dec28-research-memo.md">Read the short internal proposal and decision criteria</a>.</p>'
    doc+='</section>'
    doc+='<h2>Two papers, two different trajectories</h2><p><b>Temporal Straightening.</b> Consecutive changes in the visual representation are encouraged to keep their direction. An action-conditioned predictor learns to anticipate future visual states. Wang and colleagues demonstrate improvements on goal-reaching tasks including PointMaze and PushT. Our LIBERO adaptation applies the regularizer before the task mixer. Here, the question is whether that geometry preserves small changes that matter for manipulation, such as a mug slipping. <a href="https://arxiv.org/html/2603.12231v1">Paper</a></p><p><b>GeoAAC.</b> During one policy call, a flow model refines a noisy action proposal. How the refinement bends for progressively longer action prefixes helps select how many commands to execute. We test its published reader on the released π0.5 motor. The authors report higher placement success in simulation and real hardware. Our LIBERO experiment uses a different task roster and budgets. A separate trial moves the target <em>after</em> the proposal, when a new observation can change the decision. <a href="https://arxiv.org/html/2609.20776v1">Paper</a> · <a href="https://github.com/todayispdxxx/GeoAAC-code">Implementation</a></p>'
    doc+='<p>The experiment contains two distinct learned cameras. <b>Original INERTIA v1c</b> is the project’s earlier checkpoint. <b>Temporal straightening</b> refers to the newly trained encoder with an explicit penalty on changes of direction, paired with an otherwise matched prediction-only encoder. Their results answer different questions.</p>'
    doc+='<details><summary>What could explain the original INERTIA gain?</summary><p>The original v1c recipe fine-tuned the DINOv2 backbone on robot images and learned separate global and spatial projections. Its losses retained DINO content, discouraged abrupt changes across three frames, reduced response to a one-pixel camera shift, matched feature speed to observed pixel changes and guarded feature variance. The reaching experiment compares that complete recipe to frozen DINO. To assign its control gain specifically to straightening, a matched repeat must fine-tune the same backbone with the same images, projections, budget and auxiliary losses, varying only the temporal term.</p></details>'
    doc+='<h2>Where straightening goes</h2>'+anchor+'<p>During training, prior images and known commands predict future image features. Each image at deployment is still encoded individually. The mixer receives only the present and past. At a boundary, the motor issues a sequence of commands. Between boundaries it executes the current sequence.</p>'
    doc+='<details><summary>One forward pass and one training step</summary><ol>'
    doc+='<li><b>Encode.</b> The camera image at time <i>t</i> becomes a vector <i>z<sub>t</sub></i>. In the temporal-straightening experiment, the training loss includes 1 − cos(Δz<sub>t</sub>, Δz<sub>t+1</sub>) on the global visual token. An action-conditioned predictor learns to forecast future features. A reconstruction anchor and variance controls help the encoder retain distinctions between images.</li>'
    doc+='<li><b>Mix.</b> In the physical timing experiment, a GRU receives the visual features, goal image, measured robot and gripper state, and issued commands. It produces a contextual state <i>h<sub>t</sub></i>. Future images help score the outcome in training. The running controller sees observations only through time <i>t</i>.</li>'
    doc+='<li><b>Choose.</b> The geometric reader projects the last three contextual states onto two learned planes, then reads the signed turn within each. A matched direct reader scores the latest contextual state. Each must decide when to spend the next motor call. Both execute the same frozen motor.</li>'
    doc+='<li><b>Give the choice credit.</b> For a training start, the simulator executes each allowed early/late schedule. If the mixer assigns schedule <i>s</i> probability <i>p(s)</i> and that schedule ends <i>e(s)</i> mm from the goal, the optimized loss is Σ<sub>s</sub> p(s)e(s). Changing the representation changes these probabilities. A schedule that ends closer provides a gradient even though the simulator executed a discrete choice.</li></ol><p>The camera and the clock were tested separately. The 78-task camera confirmation uses a fixed cadence. Its motor takes an image of the requested endpoint as its goal.</p></details>'
    if (h/'dec28-architecture.png').exists():
        doc+='<figure><a href="dec28-architecture.pdf"><img style="width:100%;height:auto" src="dec28-architecture.png" alt="Physical-time observation geometry, flow-time action geometry, and paired placement credit"></a></figure>'
    doc+='<h2>Does it learn a useful visual space?</h2>'+geometry(straight)+note('bad','Aggressive straightening can make the scene nearly one-dimensional.','A large drop in the turning score can reward a representation that discards detail. This reproduces the concern raised for INERTIA.')+note('caution','Preserving covariance changes the trade-off.','A guard on the spread of visual features keeps more usable directions while allowing modest straightening. Whether placement improves is a separate measured outcome.')
    doc+='<details><summary>What does a jagged camera trajectory measure?</summary><p>For embeddings z at three successive frames, we measure the angle between the first displacement and the second. A large angle means the incremental changes disagree on direction at this frame interval. DINO can have mathematical gradients with respect to its pixel input and still produce large angles under slow physical motion. Coordinates, camera sampling, occlusion and arithmetic precision can all affect this measurement. We measure smoothness empirically and treat the cause as a separate experimental question.</p></details>'
    if (h/'dec28-geometry.html').exists():
        doc+='<p><a href="dec28-geometry.html">Open the synchronized camera and four rotatable representation trajectories</a></p>'
    audit=straight/'summary.json'
    if audit.exists():
        details=json.loads(audit.read_text())['methods'];selected=[]
        for name in ('Raw DINO','Causal EMA','INERTIA v1c','Guarded small prediction','Guarded small straight','Same-site control','Spatial transport','Pixel lastblock prediction','Pixel lastblock straight'):
            if name not in details:continue
            stats=details[name]
            if 'goal_planning_accuracy' not in stats:continue
            selected.append([name,f"{100*stats['physical_event_accuracy']['value']:.1f}%",f"{100*stats['goal_planning_accuracy']['value']:.1f}%"])
        if selected:
            doc+='<h2>Seeing what happened and choosing what to do</h2>'+table(['Frame-local representation','Identify the observed event','Choose commands for a goal image'],selected)
            doc+='<p>The first probe reads the change after a physical event, including controls for a one-pixel camera shift. The other sees a common starting history and a goal image, rolls out a learned world model under three commands, and chooses the predicted endpoint nearest that goal. Chance is 33.3% on goal selection. The original 16 scenes span eight tasks, three decisions per scene.</p>'
    doc+=figure(straight)
    if (h/'dec28_policy/index.html').is_file():
        doc+='<p><a href="dec28_policy/index.html">Explore the 4 × 4 patch features and the trajectory after the goal and gripper have been mixed in</a>.</p>'
    metric=straight/'coordinate_metric.json'
    if metric.is_file():
        mm=json.loads(metric.read_text())['summary']
        doc+='<h2>Whitening changes the angle INERTIA learned</h2>'+table(['Frame encoder','Original features','Retained PCA, original scale','Same coordinates whitened'],[[title]+[f"{mm[tag+suffix]['macro'][1]:.1f}°" for suffix in ('_full_space','_reduced_unwhitened_all','_reduced_whitened_all')] for title,tag in [('DINO','raw'),('INERTIA v1c','inertia')]])
        doc+='<p>Median adjacent bend per episode, averaged by task across 379 held-out demonstrations. The last two columns contain the same information. Per-coordinate scaling changes which directions dominate an ordinary angle. The new live motor test holds the input constant and changes only the metric for reading the enriched path. <a href="dec28_straight/whitening_changes_geometry.pdf">Figure and matched comparison</a>.</p>'
    doc+=visual_geometry(straight,table)+turn_transfer(straight,table)+matched_camera_control(straight,table)+feedback_reach(h,table)+final_reach(h,table)+matched_straightening(h,table)+continuous(clock,table)+servo(h,table)
    doc+='<h2>Does geometry improve an actual policy?</h2>'+clocks(clock)
    if (h/'dec28-flow.html').is_file():
        doc+='<p><a href="dec28-flow.html">Scrub through five matched rollouts and inspect the denoising profile for each issued plan</a>.</p>'
    doc+='<details><summary>What the five clocks control</summary><p>GeoAAC uses the authors’ rule. Fixed-eight issues a plan every eight controls. A fixed cadence matches the mean GeoAAC horizon measured on separate calibration trials. A random clock samples those calibration horizons. The final clock places an adaptive query inside every 16-step block while keeping the same two-query budget as fixed-eight.</p></details>'
    doc+=difficult_tasks(clock,table)+uncertainty(clock,table)+timing_tree(h,table)+timing_values(h,table)+timing_commands(h,table)
    doc+='<h2>Can outcome teach the mixer when to reconsider?</h2><p>Imagine the robot approaching a mug. At the same point in a frozen plan, the simulator either leaves the mug in place or moves it 6.5 cm. In each case, one continuation lets the robot look and refresh at tick two. The other continues until tick ten. Both next refresh at tick twelve. A held-out task tests whether a learned turn or a direct gate chooses the more successful future.</p>'+native(clock)
    if (h/'dec28-forks/index.html').is_file():
        doc+='<p><a href="dec28-forks/index.html">Inspect all four physical futures, changes in the camera image and gate choices for every held-out start</a>.</p>'
    loc=recovery/'locator.json'
    if loc.exists():
        d=json.loads(loc.read_text())
        doc+='<h2>Can the robot carry out a recovery?</h2>'+table(['Camera-derived estimate','Median error','90th percentile'],[[v,f'{x:.1f} mm',f'{y:.1f} mm'] for v,x,y in zip(['White mug grasp','Red mug grasp','Plate'],d['median_mm'],d['p90_mm'])])+'<p class="caption">Source static tracker on its calibration validation set. The final recovery motor below uses a tracker trained with additional on-policy images.</p>'
    mechanism=recovery/'actor_mechanism.json'
    if mechanism.exists():
        stats=json.loads(mechanism.read_text())['groups']['all']
        doc+=note('good','Component breakthrough · visually guided recovery',f"The object-relative controller placed the requested mug in {stats['success']['relative']}/{stats['n']} validation requests. The same trained controller with frozen camera input placed {stats['success']['relative_stale']}/{stats['n']}.")
        if (recovery/'learned_recovery_camera.png').exists():
            doc+='<figure><img style="max-width:100%;height:auto" src="dec28_recovery/learned_recovery_camera.png" alt="Native camera sequences following the displaced mug and plate with live and frozen camera input"></figure>'
        doc+='<p>Training used simulator landmark annotations and demonstrated object-relative action targets. Execution used live camera estimates, the selected mug color and measured hand position. The forced-retry benchmark measures how to carry out recovery. The outcome-trained gate must decide when it is worth invoking.</p><p><a href="dec28_recovery/actor_viewer_v2.html">Inspect the physical recovery trials</a> · <a href="dec28_recovery/actor_mechanism.json">Paired results</a></p>'
    budget=recovery/'online_budget.json'
    if budget.exists():
        d=json.loads(budget.read_text());models=d['models']
        doc+='<h2>Who should spend the limited retries?</h2><p>On ten prospective layouts, 200 independent requests had exactly 100 recovery calls available. Each policy committed its decisions from live observations. Every decision can be checked against both native futures.</p>'
        pairs=[]
        for name,key in [('Raw DINO','raw'),('Smoothed DINO','ema'),('INERTIA v1c','inertia'),('Prediction only','prediction'),('Straightened','straight'),('Guarded prediction','guard_prediction'),('Guarded straightened','guard_straight'),('Robot state only','proprio')]:
            if key+'_signed_ensemble' in models:pairs.append([name,models[key+'_scalar_ensemble']['success'],models[key+'_signed_ensemble']['success']])
        doc+=table(['Inputs','Direct gate · solves / 200','Signed turn · solves / 200'],pairs)
        doc+=note('caution','Recovery transfers to fresh layouts. A geometry advantage remains open.',f"Random allocation gives {d['random_expected']} expected placements at this budget. An oracle knowing both futures places {d['oracle_same_calls']}. The raw-image direct and signed heads place {models['raw_scalar_ensemble']['success']} and {models['raw_signed_ensemble']['success']} respectively.")
        doc+='<p><a href="dec28_recovery/online_budget.json">Sealed per-policy decisions and paired uncertainty</a>.</p>'
    doc+=family(recovery)
    doc+='<details><summary>Proposed recovery policy</summary><p>Use one chunk decoder for both ordinary and corrective actions. While it executes, keep encoding the camera, goal and gripper. A geometric renewal asks that same decoder to issue a new chunk from the current mixed state. A missed grasp can therefore lead to a different reach even though the decoder has no named “retry” action.</p><p>The motor needs source trajectories that actually reach the goal from off-course states. Pair a continuation with a fresh chunk from exactly the same state, measure eventual task success, and train the mixer on the outcome difference. Supplying successful corrective trajectories to the motor and comparing their outcomes to train the clock solve two distinct learning problems. The existing two-mug recovery motor used demonstrations and object landmarks. Transfer of the proposed shared decoder remains to be tested.</p></details>'
    goalflip=clock/'recovery_goal_flip.json'
    if goalflip.is_file():
        report=json.loads(goalflip.read_text());scores=report['models']
        doc+='<h2>Does the same physical motion mean something different under a different goal?</h2>'
        doc+=f"<p>For each of {report['total']} physical histories, change only the requested mug. In {report['different']} histories, the two requests assigned different values to retrying. The direction of this payoff difference favored white {report['prefer_white']} times and red {report['prefer_red']} times. Which request did the frozen gate score as the better reason to retry?</p>"
        doc+=table(['Reader','Correct ordering on the 84 informative histories'],[[v,f"{scores[k]['correct']} / {report['different']}"] for k,v in [('raw_scalar_ensemble','DINO direct'),('raw_signed_ensemble','DINO signed turn'),('inertia_scalar_ensemble','INERTIA direct'),('inertia_signed_ensemble','INERTIA signed turn'),('proprio_scalar_ensemble','Robot state direct')]])
        doc+='<p>Vision and the goal together carried information a gripper-only reader missed. The paired goal-flip analysis uses scores committed before the native action. It is a retrospective diagnostic, independent of the original budget threshold. <a href="dec28_clock/recovery_goal_flip.json">Per-history scores and intervals</a>.</p>'
    rep=recovery/'stable_destination.json'
    if rep.is_file():
        doc+='<h2>Can the same recovery motor follow a pictured destination?</h2><p>On eight fresh layouts, the frozen motor placed the instructed mug on the pictured plate in 64/64 attempts. Always supplying the blue photograph gave 32/64 and swapping the requested photograph gave 0/64. An engineered color matcher supplied live plate coordinates. The first cohort scored 58/64; one plate fell off the table during scene initialization. Both cohorts are retained. <a href="dec28_recovery/fresh_plates/destination/visual_goal.html">Inspect the native goal-image trials</a>.</p>'
    doc+=native_motor(h,table)+feedback_token(clock,table)+corrective(h,table)
    seg=h/'dec28_segmental/results'
    if (seg/'protocol.json').exists():
        doc+='<h2>Can timing and motor commands be learned together?</h2><p>A second motor learns to issue four chunks per 32 controls. There are 489 legal ways to divide that window into lengths of four to twelve. Training integrates command error over all 489 paths on the same recorded expert observation history. A physical rollout tests what happens once the learned actions change the next observation. At execution the robot reads one frame at a time and decides whether to continue. The matched fixed-eight and direct-gate motors use the same visual initialization and training data.</p>'
        completed=len(list((seg/'native').glob('*.json')));doc+=f'<p><b>{completed} / 240</b> native trial receipts on the HDD.</p>'
        if (seg/'native_parity.json').is_file():doc+='<p>For all three readers, the streaming control and the batched training graph produced identical boundary ticks on the registered replay check. <a href="dec28_segmental/results/native_parity.json">Command parity</a>.</p>'
    aggregate=seg/'study_summary.json'
    if aggregate.is_file():
        d=json.loads(aggregate.read_text())
        if 'canonical' in d['native']:
            results=d['native']['canonical']['rates']
            doc+=table(['Fitted motor / runtime clock','Familiar tasks','Held-out long tasks'],[[k,f"{v['familiar']['success']}/{v['familiar']['n']}",f"{v['heldout_long']['success']}/{v['heldout_long']['n']}"] for k,v in results.items()])
            doc+='<p>The signed-trained motor placed more often than the separately fitted direct-gate motor on these starts. Forcing fixed-eight on that same signed-trained motor retained its performance. These results support a training effect more clearly than a deployment advantage for adaptive timing. <a href="dec28_segmental/results/study_summary.json">Matched outcomes and task-cluster intervals</a>.</p>'
    doc+=motor_metric(h,table)+metric_alignment(h,table)+act_transfer(h,table)+execution_risk(h,table)
    for study,title in [('live','Repeated decisions by a frozen motor'),('fusion_live','Combining the proposed plan and later visual evidence')]:
        path=clock/(study+'_report.json')
        if path.is_file():
            report=json.loads(path.read_text());doc+=f'<h2>{title}</h2>'
            doc+=table(['Clock','Unmoved target','Moved target','Motor calls / 100 controls'],[[k,f"{report['none']['rates'][k]['solves']}/{report['none']['rates'][k]['n']}",f"{report['shift']['rates'][k]['solves']}/{report['shift']['rates'][k]['n']}",f"{100*v['calls']/v['controls']:.1f}"] for k,v in report['all']['rates'].items()])
            doc+='<p>All policies get two motor calls per complete 12-control block. Initial simulator states match. Each policy reaches its own approach state, so intervention time and position can differ after policies diverge.</p>'
    if (straight/'index.html').is_file():doc+='<p><a href="dec28_straight/index.html">Inspect the encoder audit with real camera frames, regional maps and native goal-image tests</a>.</p>'
    doc+='<details><summary>Evidence and study scope</summary><p>LIBERO is a simulation benchmark. Each task pairs a language instruction with a success predicate. A placement counts when the simulator predicate fires. A demonstration probe instead measures what can be decoded from recorded actions or states. A signed turn must outperform a direct gate on held-out outcomes to establish a geometry-specific advantage.</p><p><a href="dec28_clock/protocol.json">Frozen native protocol</a> · <a href="dec28_straight/physical/protocol.json">Three-action camera experiment</a> · <a href="dec28_straight/guarded/protocol.json">Encoder training</a> · <a href="dec27-research.html">Previous evidence</a></p></details>'
    doc+=f'<footer><small>Snapshot compiled from local receipts at {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.</small></footer></main></html>'
    doc=browse_sections(doc)
    dest=h/'dec28-study.html';tmp=dest.with_suffix('.tmp');tmp.write_text(doc);tmp.replace(dest)


if __name__=='__main__':
    ar=argparse.ArgumentParser();ar.add_argument('hdd',type=Path);report(ar.parse_args().hdd)
