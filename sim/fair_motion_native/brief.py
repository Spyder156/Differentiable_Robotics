"""Assemble a self-contained scientific summary of the actually completed native cohorts."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from html import escape
import json
from pathlib import Path

from audit import write
from panels import status
from statistics import arm


def pool(tags,mode,clock,kind='all'):
    rows=[x[kind]for k,x in tags.items() if arm(k)[::2]==(mode,clock) and x[kind].get('n',0)]
    n=sum(r['n']for r in rows)
    if not n:return '—'
    successes=sum(r['goals']for r in rows);steps=sum(r['steps']for r in rows);calls=sum(r['queries']for r in rows)
    return f'{successes}/{n} · {100*calls/steps:.2f}'


def full_grid(root,group,cases):
    path=root/group/'scores.json'
    if not path.exists():return '<p>Awaiting verified physical results.</p>'
    z=json.loads(path.read_text());tags=z['tags'];out=['<table><thead><tr><th>Trained policy and deployed clock</th><th>All</th><th>Familiar short</th><th>Withheld long</th></tr></thead><tbody>']
    names={'conventional':'Conventional chunk ACT','fixed':'Shared-trunk fixed','direct':'Direct scalar','turn':'Directed turn','magnitude':'Literal turn magnitude','magnitude_stop':'Literal magnitude, stopped cut gradient','reward_fixed_direct':'Outcome-trained scalar, shared motor','reward_fixed_turn':'Outcome-trained turn, shared motor'}
    clocks={'live':'live','at6':'periodic 6 inside each 20-tick block','at10':'periodic 10','donor':'other layout','rotated':'rotated own durations','opposite':'opposite displacement','source_mean':'source mean interval','source_shuffle':'shuffled source intervals'}
    for m,c in sorted({arm(t)[::2]for t in tags}):
        out.append('<tr><th>'+escape(names.get(m,m)+' · '+clocks[c])+'</th>'+''.join('<td>'+pool(tags,m,c,k)+'</td>' for k in ('all','familiar','long'))+'</tr>')
    out.append('</tbody></table>');out.append(f'<p>{z["completed"]:,} verified physical trajectories, {z["physical_controls"]:,} applied controls, {z["actual_queries"]:,} actual plan requests. Each numeric cell gives official goals/attempts, then paid requests per 100 controls. Seed/start attempts share task identities.</p>')
    for comp in cases:
        r=z.get('pairs',{}).get(comp,{}).get('pooled');
        if not r:continue
        ci=r['task_cluster_95_pp'];name=comp.replace('__',' versus ').replace('.',' ')
        line=f'{escape(name)}. In {r["n"]} paired starts across {r["tasks"]} task identities, only the first policy achieved the goal in {r["gain"]}, only the second in {r["loss"]}. Paired difference {r["delta_pp"]:+.1f} percentage points (95% task-cluster interval {ci[0]:+.1f} to {ci[1]:+.1f}).'
        if 'lineage' in r:line+=f' Both initial physics/cameras and the entire sensor/action history through the first distinct query agree in {r["lineage"]["strict"]}/{r["n"]} pairs.'
        out.append('<p class="finding">'+line+'</p>')
    return ''.join(out)


def physical_calibration(root):
    path=root/'native_rate/comparison/cost_contrasts.json'
    if not path.is_file():
        return ''
    contrasts=json.loads(path.read_text())['paired']
    names=('calibrated_turn.live__calibrated_direct.live','calibrated_turn.live__original_fixed.live')
    if not all(contrasts.get(name,{}).get('all',{}).get('n')==80 for name in names):
        return ''
    cross,reference=(contrasts[name] for name in names)
    familiar=cross['familiar']
    cells=[familiar['a'],familiar['b'],reference['familiar']['b']]
    rows=''.join(f'<tr><th>{label}</th><td>{item["goals"]}/{item["n"]}</td><td>{item["calls_per_100"]:.2f}</td></tr>'
                 for label,item in zip(('Directed turn','Direct scalar','Fixed ten'),cells))
    ci=familiar['task_cluster_95_pp'];before=contrasts['calibrated_turn.live__original_turn.live']['all']
    return (f'<h2>What changes when the robot pays for each new plan?</h2>'
            f'<p>Changing only the threshold on the trained geometric policy moved whole-task success from '
            f'{before["b"]["goals"]}/80 to {before["a"]["goals"]}/80. Six source instructions determined the threshold. '
            f'The two test layouts and all task outcomes were withheld from that choice.</p>'
            f'<table><thead><tr><th>Seed 11 policy</th><th>Familiar goals completed</th><th>Queries per 100 controls</th></tr></thead><tbody>{rows}</tbody></table>'
            f'<p>The directed turn uniquely solved {familiar["gain"]} familiar starts and the scalar uniquely solved '
            f'{familiar["loss"]}. Their paired difference was {familiar["delta_pp"]:+.1f} percentage points '
            f'(95% task-cluster interval {ci[0]:+.1f} to {ci[1]:+.1f}). Under closely matched familiar-task costs, '
            f'this sample supports comparable completion rates across the three policies.</p>'
            f'<p>Each adaptive policy solved {cross["long"]["a"]["goals"]} of 20 withheld long starts. Their timing '
            f'changed under transfer. The directed policy requested {cross["long"]["a"]["calls_per_100"]:.2f} plans '
            f'per 100 controls and the scalar requested {cross["long"]["b"]["calls_per_100"]:.2f}. '
            f'This separates the loss of motor competence from the drift in replanning cost.</p>')


def budget_summary(root):
    path=root/'final/9600/scores.json'
    if not path.is_file():
        return ''
    scores=json.loads(path.read_text())['pairs']
    if not all(k in scores and scores[k]['pooled']['n']==240 for k in ('turn.live__fixed.live','direct.live__fixed.live')):
        return ''
    signed=scores['turn.live__fixed.live']['pooled']['equal_mean_paid_queries']
    direct=scores['direct.live__fixed.live']['pooled']['equal_mean_paid_queries']
    rows=[]
    for budget in ('4','8','12','16','20'):
        if not (signed[budget]['in_support'] and direct[budget]['in_support']):
            continue
        values=[signed[budget]['a']['success'],direct[budget]['a']['success'],signed[budget]['b']['success']]
        rows.append('<tr><th>'+budget+'</th>'+''.join(f'<td>{v*100:.1f}%</td>' for v in values)+'</tr>')
    return ('<h2>When the planner has a query limit</h2><p>Suppose an episode ends when the policy asks for a new '
            'plan beyond its allowance. Every action up to that request was physically executed. The table compares '
            'official goal completion at equal expected planner expenditure over 240 matched starts per policy.</p>'
            '<table><thead><tr><th>Mean paid queries</th><th>Directed turn</th><th>Direct scalar</th><th>Fixed ten</th></tr></thead><tbody>'+
            ''.join(rows)+'</tbody></table><p>At eight queries, the adaptive policies can execute longer plans and reach '
            'more goals before exhausting their allowance. With sixteen queries, the fixed schedule completes more goals. '
            'Each displayed budget mixes adjacent integer limits using the observed target distribution. Rates here '
            'describe that hypothetical stopping rule. Source-calibrated unrestricted runs appear separately.</p>')


def displacement_films(root):
    films=root/'reader/films'
    receipt=films/'stress-9600__turn_11_live__turn_11_donor.json'
    if not receipt.is_file():
        return ''
    records=json.loads(receipt.read_text())
    chosen=[]
    for wanted in ([True,False],[False,True]):
        example=next((r for r in records['examples'] if r['goals']==wanted),None)
        if not example:
            continue
        name=escape(example['filename'],quote=True)
        outcome='The live clock completes this task.' if wanted[0] else 'The borrowed clock completes this task.'
        chosen.append(f'<figure><a href="films/{name}"><img loading="lazy" src="films/{name}" alt="Two matched physical robot trajectories with exterior and wrist cameras"></a>'
                      f'<figcaption><b>{outcome}</b> {escape(example["task"])}. The two clocks requested '
                      f'{example["paid"][0]} and {example["paid"][1]} plans. <code>{escape(example["id"])}</code></figcaption></figure>')
    if not chosen:
        return ''
    counts=records['outcome_categories']
    return ('<h2>What happens after the target moves?</h2><p>At 1.10 seconds the simulator shifts the real target '
            '30 mm sideways. Both robots receive images from their own scene and run the same trained motor. The left robot chooses '
            'when to replan. The right robot follows query times recorded on a different initial layout of the same task. '
            'The green marks show when the robot actually bought a new plan.</p>'
            +''.join(chosen)+f'<p>Across all {records["cases"]} seed-11 trials, only the live clock succeeded on '
            f'{counts["only_first"]}, only the borrowed clock on {counts["only_second"]}, both on {counts["both"]} '
            f'and neither on {counts["neither"]}. The films are selected by a fixed case-ID hash within each outcome, '
            'so they illustrate both ways a changed schedule can affect the physical task.</p>')


def matched_backbones(root):
    path=root/'backbone_comparison/matched16.json'
    if not path.is_file():
        return ''
    result=json.loads(path.read_text())
    rows=[]
    for mode,label in [('fixed','Fixed ten'),('direct','Direct scalar'),('turn','Directed turn')]:
        pair=result['comparison'][mode]
        rows.append('<tr><th>'+label+'</th>'+''.join(
            f'<td>{arm["goals"]}/{arm["n"]}</td><td>{arm["lifted"]}</td>'
            for arm in [pair['a'],pair['b']])+'</tr>')
    return ('<h2>Does a larger visual encoder help at the same training exposure?</h2>'
            '<p>The same 112-pixel camera images, 4,800 sampled demonstration windows, optimizer schedule and motor initialization '
            'were used with a 12-block full-width encoder and a 2-block narrow encoder. Each acted on the same 16 physical starts. '
            'A target lift requires a genuine bilateral grasp and 25 mm of height gain. A full goal also requires the task’s other clauses.</p>'
            '<table><thead><tr><th>Clock</th><th>Full encoder goals</th><th>Full lifts</th>'
            '<th>Narrow encoder goals</th><th>Narrow lifts</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
            '<p>The small number of lifts limits what this physical comparison establishes about timing. '
            'The separate 56-pixel compact actors saw eight times as many training windows at 2,400 updates.</p>')


def pulse_response_summary(root):
    path=root/'physical_pulse_response.json'
    figure=root/'reader/figures/opposite_physical_pulse.png'
    if not path.is_file() or not figure.is_file():
        return ''
    methods=json.loads(path.read_text())['cohorts'].get('stress/9600',{})
    if any(methods.get(m,{}).get('all_fits',{}).get('paired_pulses')!=36 for m in ['turn','direct']):
        return ''
    signed=methods['turn']['all_fits']
    direct=methods['direct']['all_fits']
    return ('<h2>Did seeing the disturbance change the next query?</h2>'
            '<p>Two runs of the same actor start together and receive opposite target shifts after tick 22. '
            'The first possible visual response is at tick 23. This post-hoc check uses all six task identities, '
            'two layouts and three fits. It measures timing before differences in earlier commands can explain a changed query.</p>'
            '<a href="figures/opposite_physical_pulse.pdf"><img loading="lazy" src="figures/opposite_physical_pulse.png" '
            'alt="Actual synchronized wrist and exterior images before and after opposite physical displacements"></a>'
            f'<p>All {signed["strict"]} signed-turn pairs had identical recorded pre-shift inputs and commands. '
            f'The first changed camera altered their measured 96-D state in {signed["immediate_changed_state"]}/{signed["strict"]}. '
            f'The query decision changed immediately in {signed["immediate_changed_query"]}/{signed["strict"]}. '
            f'{signed["eligible_in_both_on_first_observation"]} pairs could make a free choice at that instant. '
            f'The clocks eventually diverged on {signed["different_query_in_common_time"]}/{signed["strict"]}. The median lag '
            f'among these pairs was {signed["median_ticks_to_first_different_query_among_changed"]/20:.2f} seconds. '
            f'In {signed["query_at_or_before_first_action_divergence"]} pairs their previously applied commands were still '
            'identical when the timing first diverged.</p>'
            f'<p>The direct scalar had {direct["strict"]}/{direct["paired_pulses"]} exact pre-shift pairs. Its represented state changed immediately in '
            f'{direct["immediate_changed_state"]}, and its clock responded immediately in {direct["immediate_changed_query"]}. '
            'The page retains all official outcomes, including the pair with a pre-shift mismatch. An image-sensitive path '
            'can therefore coexist with a clock that often keeps the current plan.</p>')


def withheld_goal_progress(root):
    path=root/'native_goal_progress.json'
    if not path.is_file():
        return ''
    cohort=json.loads(path.read_text())['cohorts'].get('final/9600',{})
    summary=cohort.get('policies',{})
    modes=[('conventional','Conventional ACT'),('fixed','Fixed ten'),('direct','Direct scalar'),('turn','Directed turn')]
    if any(summary.get(m,{}).get('withheld_long',{}).get('n')!=60 for m,_ in modes):
        return ''
    rows=[]
    for mode,label in modes:
        data=summary[mode]['withheld_long']
        rows.append('<tr><th>'+label+'</th>'+''.join(f'<td>{data[key]}/{data["n"]}</td>' for key in
                    ('touched_target','lifted_target','new_clause_ever','goal'))+'</tr>')
    return ('<h2>How far did the motors get on unseen long instructions?</h2>'
            '<p>All ten held-out instructions specify at least one free object. We scored finger contact, a bilateral target grasp '
            'with 25 mm of lift, and each official goal predicate on every simulator tick. A predicate such as “bowl inside the cabinet” '
            'counts as new only if it was false at reset. These outcome measurements stay outside the policy.</p>'
            '<table><thead><tr><th>Policy</th><th>Touches target</th><th>Holds target above 25 mm</th><th>Meets any new predicate</th>'
            '<th>Whole goal</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
            '<p>Each row contains three fits, two layouts and ten instructions. Most failures occur before physical acquisition. '
            'The fixed actor placed a bowl inside the cabinet on one start and left the cabinet open. The full task required both conditions.</p>')


def clock_order(root):
    path=root/'final/9600/scores.json'
    coverage=root/'donor_coverage.json'
    if not path.is_file() or not coverage.is_file():
        return ''
    pairs=json.loads(path.read_text())['pairs']
    comparisons=[pairs.get('turn.live__turn.'+clock,{}).get('pooled',{}) for clock in ['donor','rotated','at10']]
    if any(pair.get('n')!=240 for pair in comparisons):
        return ''
    donor,rotation,periodic=comparisons
    overlap=json.loads(coverage.read_text()).get('all_fits',{}).get('final/9600/turn_donor',{})
    if overlap.get('n')!=240:
        return ''
    treatments=[('Live geometric clock',donor['a']),('Clock from another layout of the same task',donor['b']),
                ('Own durations shifted in order',rotation['b']),('New plan every ten controls',periodic['b'])]
    rows=''.join(f'<tr><th>{k}</th><td>{v["goals"]}/240</td><td>{v["calls_per_100"]:.2f}</td></tr>' for k,v in treatments)
    low,high=rotation['task_cluster_95_pp']
    return ('<h2>Does the order of the action chunks matter?</h2>'
            '<p>We kept the trained action generator and physical start fixed, then changed its query clock. At every request, '
            'the very same motor predicted fresh commands from its own current images. Counts include all three fits and both layouts.</p>'
            '<table><thead><tr><th>Clock driving the geometric motor</th><th>Whole goals</th><th>Queries per 100 controls</th></tr></thead><tbody>'
            +rows+'</tbody></table>'
            f'<p>Rotating the complete duration list from the same episode preserves the available lengths and moves their order by half a cycle. '
            f'Live timing achieved {rotation["gain"]} unique goals and lost {rotation["loss"]} others, a difference of {rotation["delta_pp"]:+.1f} '
            f'percentage points (95% task-cluster interval {low:+.1f} to {high:+.1f}). This diagnostic requires an earlier completed '
            'live rollout from the very same start.</p>'
            f'<p>A separate layout supplies an independent same-task clock. When a short donor ends before its recipient, '
            f'we cycle the donor’s completed intervals to obtain the counts in the table. Ending both recipients while the donor’s actual timing '
            f'is still observed gives {overlap["future_live"]["success"]}/240 live versus {overlap["future_donor"]["success"]}/240 borrowed '
            f'(95% task-cluster interval for the difference {overlap["task_cluster_95_pp"][0]:+.1f} to {overlap["task_cluster_95_pp"][1]:+.1f} points).</p>')


def training_scale(root):
    path=root/'training_exposure.json'
    if not path.is_file():
        return ''
    result=json.loads(path.read_text())
    rows=[]
    for mode,label in [('conventional','Conventional ACT'),('fixed','Fixed ten'),('direct','Direct scalar'),('turn','Directed turn')]:
        values=result['policies'][mode]
        cells=[]
        for s in result['updates']:
            x=values[str(s)]['all']
            cells.append(f'<td>{x["goals"]}/{x["n"]} · {x["calls_per_100"]:.2f}</td>')
        rows.append('<tr><th>'+label+'</th>'+''.join(cells)+'</tr>')
    return ('<h2>What does more action training buy?</h2>'
            '<p>The same seed and enrolled physical starts were used at three points in each training run. All fits used the same '
            '1,183 source demonstrations. Repeated sampling gave 9,600, 38,400 and 153,600 training windows respectively. '
            'Each cell shows full goals achieved and paid queries per 100 physical controls. An adaptive actor can change both its '
            'ordered commands and the times when it buys a plan as training proceeds.</p>'
            '<table><thead><tr><th>Policy</th><th>600 updates</th><th>2,400 updates</th><th>9,600 updates</th></tr></thead><tbody>'
            +''.join(rows)+'</tbody></table>')


def independent_duplicate(root):
    path=root/'independent_fixed_motor_duplicate.json'
    if not path.is_file():
        return ''
    cases=json.loads(path.read_text())['target'].values()
    n=len(cases)
    resets=sum(all(r['reset_components']) for r in cases)
    whole=sum(r['same_duration'] and r['same_query_schedule'] and r['same_terminal'] for r in cases)
    actions=sum(r['first_differences']['commands'] is None for r in cases)
    exact=sum(r['exact'] for r in cases)
    return (f'<p>A second native implementation independently executed the 2,400-update fixed-clock motor from all {n} starts. '
            f'The four reset signatures agreed on {resets}/{n}. Episode duration, paid query times and official goal agreed together on '
            f'{whole}/{n}. Applied commands were byte-identical on {actions}/{n}, and the full observed camera, state, proposal and command '
            f'tapes agreed on {exact}/{n}. All original trajectories are retained. Each exception and its first changed tick are recorded '
            'in <code>independent_fixed_motor_duplicate.json</code>.</p>')


def calibrated_pulse(root):
    path=root/'native_rate/shift_comparison/cost_contrasts.json'
    coverage=root/'donor_coverage.json'
    if not path.is_file() or not coverage.is_file():
        return ''
    pairs=json.loads(path.read_text())['paired']
    keys=['calibrated_turn.live__'+name for name in ('calibrated_turn.opposite','calibrated_turn.donor','calibrated_direct.live','original_fixed.live')]
    if any(pairs.get(k,{}).get('all',{}).get('n')!=24 for k in keys):
        return ''
    opposite,donor,scalar,fixed=(pairs[k]['all']for k in keys)
    support=json.loads(coverage.read_text()).get('all_fits',{}).get('native_rate/stress/9600/turn_opposite',{})
    if support.get('n')!=24:
        return ''
    rows=[]
    for label,v in [('Live directed turn',opposite['a']),('Same layout, opposite direction clock',opposite['b']),
                    ('Other layout, same direction clock',donor['b']),('Live direct scalar',scalar['b']),('Original fixed ten',fixed['b'])]:
        rows.append(f'<tr><th>{label}</th><td>{v["goals"]}/{v["n"]}</td><td>{v["lifted"]}</td><td>{v["calls_per_100"]:.2f}</td></tr>')
    return ('<h2>Can timing distinguish which way the target moved?</h2><p>This exploratory extension reused all 24 registered '
            'task/layout/direction starts from the earlier displacement panel. The motor and threshold stayed frozen at their '
            'previous source values. Timing came either from the current scene, the opposite movement in this same scene, or '
            'the same movement on another initial layout. Each run paid for the plans it actually used.</p>'
            '<table><thead><tr><th>Timing intervention</th><th>Whole goals</th><th>Target lifts</th><th>Queries per 100 controls</th>'
            '</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
            f'<p>The live motor uniquely succeeded on {opposite["gain"]} starts versus the opposite-direction clock and lost '
            f'{opposite["loss"]}. The task-cluster interval for their difference spans {opposite["task_cluster_95_pp"][0]:+.1f} to '
            f'{opposite["task_cluster_95_pp"][1]:+.1f} percentage points. When both runs are stopped as soon as the donor’s '
            f'observed timing ends, live completes {support["future_live"]["success"]}/24 and the opposite clock '
            f'{support["future_donor"]["success"]}/24. The evidence covers one fitted motor and six task identities.</p>')


def decorate(title,body):
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+escape(title)+'''</title><style>body{margin:0;background:#f6f4eb;color:#203731;font:16px/1.55 system-ui,sans-serif}main{max-width:1080px;margin:35px auto;padding:0 22px 60px}h1,h2,h3{font-family:Georgia,serif;line-height:1.1;font-weight:500}h1{font-size:clamp(36px,5vw,62px);margin-bottom:14px}h2{font-size:29px;margin:38px 0 11px}p{max-width:86ch}li{margin-bottom:.6em}a{color:#006357}img{max-width:100%;background:white}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:7px 10px;text-align:left;border-bottom:1px solid #bec9bf}table th{font-weight:560}.finding{border-left:3px solid #7b998c;padding-left:14px}.meta{color:#5a675e}.links{display:flex;gap:1.2em;flex-wrap:wrap}.wide{overflow:auto}nav{margin:22px 0;padding:14px 0;border-block:1px solid #bdcac1}details{border-bottom:1px solid #bdcac1}summary{padding:12px 0;cursor:pointer;font-weight:600}section{scroll-margin-top:20px}</style><main>'''+body+'</main></html>'


def report(root):
    cover=status(root);reg=json.loads((root/'protocol.json').read_text());body=['<h1>Motion-based action timing in a physical control loop</h1>',
      '<p>A robot can represent its recent interaction as a continuous path in a learned state space. This study asks whether a change of direction on that path identifies a moment when predicting a new action plan helps the actual task.</p>',
      '<p class="links"><a href="index.html">Inspect paired exterior/wrist rollouts and rotate the representations</a><a href="tasks.html">See every task, training seed and start</a><a href="films/index.html">Watch the paired native films</a><a href="figures/pipeline.pdf">Download the architecture figure</a></p><img src="figures/pipeline.png" alt="Measured architecture and decision">',
      '<h2>What changes in this experiment</h2><ol><li>At each native 50-ms tick, the robot receives synchronized exterior and wrist images, real hand and jaw measurements, its last applied 7-D command and the instruction. Only observed images enter the causal mixer. Disturbed-object identity and goal completion are logged for scoring.</li>',
      '<li>The mixer combines visual regions with action and instruction context. A directed-turn readout compares two normalized recent tangents on the plan-conditioned 96-D path. A free scalar head has the same task inputs and an alternative readout. The literal-angle readout triggers on the size of the turn across all 96 coordinates. It has no learned projection or additive age bias. The mixer still sees the remaining plan and its age, so it can learn a time-dependent trajectory. The original image network can itself learn from action training.</li>',
      '<li>A clock requests a new ordered 20-command plan 3–20 ticks after its last request. Between requests the robot takes the next command previously predicted. At every donor-controlled cut it predicts a genuinely new plan from the current recipient scene. Each pair shares the official scene start.</li>',
      '<li>The 30 familiar instructions span spatial, object and goal suites. Ten additional tasks from LIBERO-10 are withheld from action fitting. Their longer-horizon composition and unseen instructions vary together. Two official initial states per task (18 and 34) give 80 nominal states. Underlying pretrained camera data can have historical robot-image exposure.</li></ol>']
    sections=[('cost','Matched planning costs',physical_calibration),('timing','Live versus borrowed timing',clock_order),
              ('films','Displacement films',displacement_films),('response','Camera response',pulse_response_summary),
              ('query-limit','Planning limits',budget_summary),('held-out','Progress on unseen tasks',withheld_goal_progress),
              ('camera-width','Camera width',matched_backbones),('training','Training exposure',training_scale),
              ('shift-direction','Live versus opposite shift',calibrated_pulse)]
    navigation=[]
    for anchor,label,render in sections:
        content=render(root)
        if content:
            navigation.append(f'<a href="#{anchor}">{escape(label)}</a>')
            body.append(f'<section id="{anchor}">{content}</section>')
    navigation.append('<a href="#cohorts">Detailed results by experiment</a>')
    body.insert(2,'<nav aria-label="Study findings" class="links">'+' '.join(navigation)+'</nav>')
    groups=[('Historical shared-motor clock', 'pilot',['reward_fixed_turn.live__reward_fixed_turn.donor','reward_fixed_turn.live__reward_fixed_direct.live']),('Mature compact actors','final/9600',['turn.live__direct.live','turn.live__turn.donor','turn.live__turn.at10','turn.live__turn.source_mean']),('Physical target displacement','stress/9600',['turn.live__turn.donor','turn.live__turn.opposite','turn.live__direct.live']),('Online physical calibration','native_rate/final/9600',['turn.live__direct.live','turn.live__turn.donor']),('Independent matched-cost 9/39 replication','rate_replication/final/9600',['turn.live__turn.donor','turn.live__direct.live','turn.live__fixed.live']),('Full-width 112-pixel camera','intact/final/2400',['turn.live__direct.live','turn.live__turn.donor']),('Fixed curvature magnitude and its training credit','literal/final/9600',['magnitude.live__magnitude_stop.live','magnitude.live__magnitude.donor']),('112-pixel compressed-backbone bridge','bridge/final/2400',['turn.live__direct.live']),('Sealed independent layout replication','reserve/final/2400',['turn.live__turn.donor']),('Earlier compact training exposures','final/600',[]),('Intermediate compact exposure','final/2400',[])]
    groups.extend([('Full-width camera under physical displacement','intact/stress/2400',['turn.live__direct.live','turn.live__turn.donor']),
                   ('Exploratory physical displacement at source-calibrated rates','native_rate/stress/9600',['turn.live__direct.live','turn.live__turn.donor','turn.live__turn.opposite'])])
    body.append('<h2 id="cohorts">Detailed results by experiment</h2>')
    for title,group,comp in groups:
        if not (root/group/'scores.json').exists():continue
        anchor=group.replace('/','-')
        body+=[f'<details id="cohort-{anchor}"><summary>{escape(title)}</summary><div class="wide">',
               full_grid(root,group,comp),'</div></details>']
    body+=['<h2>What the controls answer</h2><ul><li><b>Borrowed timing</b> preserves the trained motor, instruction and exposure. The recipient runs on its own live images. A difference in paid queries can still occur when a policy succeeds earlier or the recipient outlasts its donor.</li>',
      '<li><b>Physical source-rate matching</b> uses six source-validation instructions at layout 7 to choose one threshold per actor. Selection sees only consumed ticks and queries. The frozen thresholds are independently checked on source layout 26 and deployed on 18/34. Equal-mean query curves in the interactive reader use a separate prespecified abort-at-cap intervention.</li>',
      '<li><b>Displacement</b> moves one actual named free object 30 mm along either world-y direction after the action for tick 22 is chosen. The first changed camera can arrive at tick 23. Closed-loop same-layout opposite-pulse controls receive the duration tape observed for the opposite displacement. Every case counts, including no-touch and failed cases.</li>',
      '<li><b>Training exposure</b> At 2,400 updates the compact camera consumed 38,400 sampled windows (batch 16). The intact 12-block camera consumed 4,800 (batch 2). A separate 112-pixel narrow-backbone control matches that smaller 4,800-window exposure. The mature compact comparison uses 153,600 sampled windows per fit. Each window can revisit existing frames from the same 1,183 demonstrations.</li>',
      '<li><b>Projection</b> is for the reader. The policy computes a cut in its native high-dimensional coordinates. Three display PCs can distort turn angles. Each 4×4 feature-color panel maps three source-calibrated principal coordinates of the 32-D regional tokens to RGB; colors from independent fits need not identify the same concept.</li></ul>',
      '<h2>Evidence and scope</h2><p>Reported task success uses LIBERO’s terminal clauses. Named-target acquisition is independently recorded as a real bilateral grasp and held height gain above 25 mm. Rendering artifacts, incomplete optional stages and any paired-prefix mismatch remain auditable.</p>',independent_duplicate(root),
      f'<p class="meta">Native evidence ledger updated {escape(cover["updated_utc"])}. Across predefined weighted, pilot and auxiliary stages, {cover["completed_registered"]:,} of {cover["registered"]:,} enrolled paths have a trace. The finite threshold-search source cases are reported separately. Full per-episode SHA-256 receipts and raw arrays remain in the adjacent native study folder.</p>']
    dest=root/'reader'/'report.html';tmp=dest.with_suffix('.part');tmp.write_text(decorate('Motion-based action timing in a physical control loop',''.join(body)));tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
