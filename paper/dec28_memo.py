"""Write a short research decision from the completed native study receipts."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def build(h):
    clock=h/'dec28_clock';camera=h/'dec28_straight'
    p=camera/'offgrid/results.json'
    if not p.is_file():return
    methods=read(p)['metrics'];i=methods['inertia_white_euclidean_t8__local']['all'];d=methods['dino_white_euclidean_t8__local']['all']
    pp=lambda v:f"{100*v:.1f}%"
    lines=['# Learning action tokens from the geometry of robot motion','',
           '**Internal research decision.** Continue developing the action-aware visual representation. The geometric boundary still needs an independent held-out task-success advantage over a direct replanning gate at the same motor-call budget.','',
           '## The proposal','',
           'A robot sees a mug rise with its hand. Its current lift chunk can continue. If the hand rises empty, the goal and the new evidence should change the mixed state enough to justify a different chunk. The encoder receives camera observations. The causal mixer adds the instruction, gripper state and command history. Task outcomes supply the training signal for deciding when a turn matters. No human labels specify what a grasp should look like across episodes.','',
           '## How the two papers change the claim','',
           '- Wang and colleagues train a visual encoder and an action-conditioned predictor. Consecutive visual displacements are encouraged to align, which helps gradient planning in their goal-reaching settings. We applied that regularizer to the frame representation before goal and robot context enter the mixer. [Temporal Straightening for Latent Planning](https://arxiv.org/html/2603.12231v1)',
           '- Chen and colleagues already use geometry to adapt action duration. Their signal comes from how action prefixes change during one flow-model inference. Our proposed signal comes from how the robot’s interpretation changes during physical execution, including evidence that arrived after the current plan was issued. [GeoAAC](https://arxiv.org/html/2609.20776v1)','',
           '## What we can demonstrate','',
           f'1. **Original INERTIA transfers useful visual motor information.** Given a desired endpoint image on 22 instructions excluded from calibration, the original INERTIA selected the correct new command {pp(i["exact"]["mean"])} of the time, compared with DINO at {pp(d["exact"]["mean"])}. Mean physical endpoint error was {i["mean_tip_error_mm"]["mean"]:.2f} vs {d["mean_tip_error_mm"]["mean"]:.2f} mm. Both ran in FP32, retained 544 coordinates, used source-whitened distance and independently chose the same 16 neighbors. INERTIA read direction better and magnitude worse. Original-scale distance removed the exact-choice gain. The test measured 66 initial states and 1,056 novel action endpoints. [Registered comparison](dec28_straight/offgrid/results.json)',
           '2. **Some turns carry information across instructions.** The halfway change in visual tangent identified one of four cardinal commands in 45.0% of INERTIA cases versus 26.3% with DINO. Chance was 25%. On eight unpracticed bearings, tangent change reached 19.9% versus 12.1%, while endpoint direction reached 44.7% versus 29.8%. A signed-plane-only readout reached 14.6% versus 13.1%. Its paired interval included zero. These are measurements of frozen cameras. [Observed trajectories](dec28_straight/turn_transfer/index.html) · [New bearings](dec28_straight/turn_transfer/offgrid_summary.json)',
           '3. **The familiar-task motor benefited more clearly from prediction than straightening.** At fixed timing the action-predictive camera solved 68/72, DINO 64/72, and prediction plus straightening 64/72. These are three fitted seeds on 24 matched familiar starts. Each scored 0/24 on a separate withheld long-task panel. [Native trials](dec28_policy/audit/summary.json)',
           '4. **Timing can matter, and geometry has a strong direct competitor.** When a target moved after a π0.5 plan was issued, all five adaptive readers solved the same 12/16, compared with 10/16 for fixed timing at the same budget. On 200 two-mug requests with exactly 100 retries, the INERTIA direct gate placed 139, the signed gate placed 127, and perfect hindsight could place 140. The recovery motor received landmark and demonstration supervision. [π0.5 outcomes](dec28_clock/live_report.json) · [Recovery allocation](dec28_recovery/online_budget.json)',
           '5. **Feedback inside a token needs its own training evidence.** The first option motor received fresh visual and gripper changes every tick and solved 7/36 familiar trials. An independently fitted open-loop option solved 20/36. Removing the held token or freezing feedback in the trained live controller gave 0/36. [All token controls](dec28_clock/options/summary.json)']
    if (camera/'closed_reach/results.json').is_file():
        lines+=['','## From goal images to closed-loop movement','',
                'With four actions and fresh camera feedback, INERTIA reached within 10 mm on 73/176 unfamiliar goal images, versus 29/176 for DINO (+25.0 percentage points, task interval +14.2 to +35.2). The registered primary outcome was mean endpoint error, 24.10 versus 32.09 mm (difference −7.98 mm, interval −16.62 to +1.03). Both encoders improved when allowed to see the result of their previous action. INERTIA reached more goals precisely and still had large misses. [All simulated reaches](dec28_straight/closed_reach/results.json)']
    if (camera/'confirm_reach/results.json').is_file():
        lines+=['','**Confirmatory breakthrough.** On all 78 remaining LIBERO-90 task IDs, the frozen original INERTIA and DINO controllers reached mean errors of 18.52 and 30.73 mm. The paired reduction was 12.21 mm (95% task interval 6.52–17.82 mm). INERTIA reached within 10 mm on 80/156 goals and DINO reached 28/156. The direction of the primary effect survived grouping by 65 instruction texts, by 20 scene families, and by both together. Forty-one task IDs reused a previous scene setup. The worst INERTIA miss reached 167 mm. This establishes a benefit on four-step simulated visual reaching and motivates an object-manipulation transfer test. [Frozen confirmation and sensitivity analyses](dec28_straight/confirm_reach/results.json)']
    full=camera/'paired_camera/cross/summary.json'
    if (camera/'paired_camera/command_contrast.json').is_file():
        lines+=['','On the same 156 goal-generating paths we measured the physical and visual turns between successive eight-control movements. Repeating a command versus switching direction gave 20.5° versus 54.9° at the actual hand, 32.8° versus 61.5° in original INERTIA, and 95.1° versus 101.8° in DINO. The additional turn separation for INERTIA was 22.0° (paired 95% task interval 17.9° to 26.2°). This is physical motion encoded before context mixing. [Matched command changes and images](dec28_straight/paired_camera/command_contrast.json)']
    if full.is_file():
        comparison=read(full);a=comparison['all'];models=a['arms'];lo,hi=a['task_interval_mm']
        lines+=['','**Isolating the unmixed straightening loss.** We froze paired prediction-only and straightened cameras at three fit seeds, then executed each of the six cameras on every one of the same 156 goals. This holds architecture, training images, covariance protection and motor readout constant within a fit. '
                f'Prediction averaged {models["prediction"]["mm"]:.2f} mm and adding straightening averaged {models["straight"]["mm"]:.2f} mm. The paired difference was {a["paired_mm"]:+.2f} mm (95% task interval {lo:+.2f} to {hi:+.2f}). The 468 pairs reuse 78 task IDs. This is a compact head on DINO, while original INERTIA fine-tunes the backbone. [All camera replays](dec28_straight/paired_camera/index.html) · [Paired seed and task effects](dec28_straight/paired_camera/cross/summary.json)']
    replication=clock/'metric_replication/summary.json'
    if replication.exists():
        new=read(replication)
        if 'old' in new:
            lines.extend(['','## Prospective replication of the motor-training effect','',
                          'The initial 21/48 versus 10/48 appeared when two INERTIA motors used different angular metrics during training and both subsequently ran at fixed-eight. The follow-up kept every one of the 24 other familiar instructions.'])
            for k,name in [('old','Original fits on new physical starts'),('new','Two independently fitted seeds'),('withheld','Six instructions withheld during motor training')]:
                if k in new:
                    r=new[k]['rates'];ci=new[k]['contrast']['native_minus_whitened']['interval']
                    lines.append(f'- {name}. Original metric {r["native"]["success"]}/{r["native"]["n"]}, whitened {r["whitened"]["success"]}/{r["whitened"]["n"]}, fixed-trained {r["fixed"]["success"]}/{r["fixed"]["n"]}. Paired original-minus-whitened interval {100*ci[0]:+.1f} to {100*ci[1]:+.1f} percentage points.')
            lines.extend(['','The pretrained camera may have seen the six excluded instructions. [Every paired contrast](dec28_clock/metric_replication/summary.json)'])
    control=clock/'metric_controls/summary.json'
    if control.is_file():
        r=read(control)['rates'];native=r['native'];p1=r['permutation_a'];p2=r['permutation_b']
        lines+=['',f'On two further initializations per task, the same two independent fit seeds gave original metric {native["success"]}/{native["n"]}, whitened {r["whitened"]["success"]}/{native["n"]}, and equally anisotropic randomized metrics {p1["success"]} and {p2["success"]}/{native["n"]}. Using the unmixed image geometry reached {r["appearance"]["success"]}/{native["n"]}, while exchanging timing signals between training examples reached {r["misaligned"]["success"]}/{native["n"]}. The favorable first result does not isolate the intended mechanism. [Orientation and timing controls](dec28_clock/metric_controls/summary.json)']
    if (clock/'act_metric/verified.json').is_file():
        lines+=['','The stronger ACT also separated a changed training signal from a task-success gain. With identical fixed-ten execution, original-scale training solved 52/60 familiar trials, fixed-split training 52/60, whitened 54/60, permuted 53/60 and the unchanged motor 48/60. Each was 0/20 on withheld tasks. [All 400 ACT transfers](dec28_clock/act_metric/index.html)']
    if (h/'dec28_timing_tree/summary.json').is_file():
        lines+=['','## Can an outcome teach the clock?','',
                'We executed the four physically possible timing choices for every reach while holding the motor and its four-call budget fixed. A two-decision causal mixer learned directly from terminal errors. On 132 held-out requests, timing changed whether the hand reached 5 mm on 34. The signed-turn reader and direct gate both averaged 19.5 mm, versus 18.9 mm for fixed-eight. Perfect hindsight over the four schedules averaged 16.5 mm. Replaying the selected branch online reproduced all 16 tested action sequences and final states exactly. [All counterfactual futures](dec28_timing_tree/viewer/index.html)']
    values=h/'dec28_timing_values/summary.json'
    if values.is_file():
        study=read(values);r=study['rates'];d=study['paired']['signed minus direct']['mm'];lo,hi=d['interval']
        lines+=['',f'We then collected 180 further source requests, fitted a reader to the measured cost of each individual timing decision, and tested on 72 fresh requests from 24 additional task IDs. Mean error was {r["signed"]["mm"]["mean"]:.2f} mm for signed turns, {r["direct"]["mm"]["mean"]:.2f} mm for the direct gate and {r["fixed8"]["mm"]["mean"]:.2f} mm for fixed timing. Signed minus direct was {d["mean"]:+.2f} mm (95% task interval {lo:+.2f} to {hi:+.2f}). Hindsight reached {r["hindsight"]["mm"]["mean"]:.2f} mm. All {study["online_exact"]} live checks reproduced their selected action trace and final state. [Second timing study](dec28_timing_values/summary.json)']
    if (clock/'broad_report.json').is_file():
        lines+=['','## How GeoAAC behaved on the released π0.5 motor','',
                'A fixed-eight screening policy ran on two initializations for each of 78 additional LIBERO-90 task IDs. Twenty-two tasks were prospectively selected across difficulty groups, then tested on four fresh starts each. GeoAAC solved 45/88, fixed-eight 46/88 and source-calibrated random durations 48/88. A budget-constrained GeoAAC variant solved 50/88, with eight wins and four losses versus fixed-eight (paired interval −3.4 to +12.5 percentage points). Across 24 physically matched starts, the change in its one-pass plan score after a target displacement tracked the change in multi-sample action variability (Spearman 0.76 for ten-control plans). These results support a signal within the plan and leave its deployment advantage uncertain in our setup. [Task outcomes](dec28_clock/broad_report.json) · [Independent proposal draws](dec28_clock/uncertainty_audit.json)']
    lines+=['','## The decision for a collaboration','',
            'The camera result and the exact counterfactual simulator provide a concrete basis for an internal proposal. The paper-level action-token claim needs a motor capable of both continuing and recovering on unfamiliar instructions. Across an initial 48 held-out π0.5 decisions, late refresh already solved 45. Perfect hindsight could solve 46. This panel allowed only one additional success above the strongest constant decision.','',
            'A separate ablation addresses the camera claim. Original INERTIA fine-tuned DINOv2 on robot images with several objectives. Train two replicas of that recipe on identical source videos, changing only the temporal penalty, and repeat the frozen reaching test. This distinguishes the effect of straightening from the other benefits of adapting DINO to robot imagery.','',
            'A decisive transfer case would show the exact same white mug being lifted under two goals. If the request is for the white mug, continuing can succeed. If the request is for the red mug, recovery can succeed. Both candidate readers receive identical visual evidence, language, gripper history and motor access. Each branch earns credit from its eventual placement. The goal swap is an evaluation control and supplies no boundary label.','',
            'Use source-only pilot data to select task families in which the motor can both finish and fail and the two continuations sometimes disagree. Freeze a separate set of instructions, interventions and initial states before training. On that set compare geometric, direct and fixed timing with one motor, matched observations and matched calls. Count whole-task successes and report both directions of paired flips with instruction-cluster intervals. Fit seeds reuse physical starts. Treat the instruction as the unit for transfer.','',
            '[Interactive experiment reader](dec28-study.html)']
    dest=h/'dec28-research-memo.md';tmp=dest.with_suffix('.part');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('hdd',type=Path);build(parser.parse_args().hdd)
