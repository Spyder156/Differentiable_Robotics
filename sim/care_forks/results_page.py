"""Publish the denominators, query budgets and tested conclusion beside the actual motions."""
from html import escape
import json
from pathlib import Path
from study import ROOT,ARMS
from predict import METHODS

def build():
    from study import HERE,digest
    import shutil
    shutil.copyfile(HERE/'README.md',ROOT/'reader/dataset.md')
    index={}
    for split in ('fit','validation','test'):
        records=(ROOT/split/'transport.jsonl').read_text().splitlines()
        index[split]={r['name']:dict(sha256=r['sha'],bytes=r['size'])for r in map(json.loads,records)}
    (ROOT/'reader/raw_index.json').write_text(json.dumps(index,separators=(',',':')))
    from within_scene import evaluate,register
    from study import record
    register();within={k:evaluate(k)for k in ('fit','validation','test')}
    record(ROOT/'within_scene.json',within);record(ROOT/'reader/within_scene.json',within)
    from recording import create
    create('test')
    from render_sensitivity import run
    robustness=run()
    from physical_geometry import summarize
    physical={k:summarize(k)for k in ('fit','validation','test')};record(ROOT/'reader/physical_geometry.json',physical)
    record(ROOT/'physical_geometry.json',physical)
    s=json.loads((ROOT/'summary.json').read_text());out=ROOT/'reader';parts=[]
    title='Do sharp turns identify when the robot should slow down?'
    parts.append(f'<h1>{title}</h1><p>The same frozen action-chunking Transformer (ACT) drove the arm in every run. This is the mature seed-11 dual-camera motor trained for 9,600 updates in the earlier study. An independently frozen observer mixes 12 camera and robot measurements with the current action plan. At one event per episode, six simulator runs shared the complete camera, joint and command history and then took different actions. Success means every official LIBERO task clause was satisfied.</p><nav><a href="test.html">Compare all held-out camera rollouts</a> · <a href="fit.html">Source replays</a> · <a href="validation.html">Validation replays</a> · <a href="recordings/care-forks.rrd">Open the Rerun recording</a> · <a href="dataset.md">Dataset schema</a> · <a href="raw_index.json">Native file checksums</a></nav>')
    parts.append('<h2>Physical outcome and cost</h2><p>Counts below use reached events with exact pre-action state, both images, command history and motor plan across all six branches. The registered denominator also includes runs ending before the requested event.</p>')
    labels=dict(fit='Training · 18 familiar instructions, layouts 4, 14, 27',validation='Validation · same 18 instructions, layout 26',test='Test · 28 instructions, layouts 21 and 43')
    names=dict(zip(ARMS,['Normal','Half speed for four controls','Hold four, then query','Hold four only','Continue four, then query','Query immediately']))
    for split in ('test','fit','validation'):
        m=s['denominators'][split];p=s[split]['all'];parts.append(f"<h3>{labels[split]}</h3><p>{p['n']} exact events of {m['registered']} registered, {m['reached']} reached, {p['unique_resets']} physical resets and {p['unique_reset_ticks']} different reset/time pairs. At {p['any_different_terminal']} exact events, at least one branch changed the terminal goal: at {p['opportunity_signs']['all_six']['some_action_rescues']} a branch rescued a failed ordinary trajectory; at {p['opportunity_signs']['all_six']['some_action_spoils']} a branch spoiled a successful ordinary trajectory.</p>")
        parts.append('<table><tr><th>What changed after the fork</th><th>Goals</th><th>Gained</th><th>Lost</th><th>Plan queries</th><th>Controls</th><th>Queries / 100 controls</th></tr>')
        for k in ARMS:
            c=p['constant_controls'][k];parts.append(f"<tr><td>{names[k]}</td><td>{c['goals']}/{p['n']}</td><td>{c['gains']}</td><td>{c['losses']}</td><td>{c['calls']}</td><td>{c['steps']}</td><td>{100*c['calls']/c['steps']:.2f}</td></tr>")
        parts.append('</table>')
    parts.append('<p>All branches preserve the original ten-control replanning calendar. Four half-speed controls advance two old plan positions. If the episode reaches the next scheduled query, that query replaces the remaining old plan, so the slowdown also omits two old planned positions. A four-control hold omits four. Task-level outcomes combine this change in plan progress with the physical pause and subsequent visual feedback.</p>')
    inter=json.loads((ROOT/'test/release/dynamics.json').read_text())
    dx=inter['hold_by_refresh_interaction'];lo,hi=inter['hold_by_refresh_task_ci']
    parts.append(f"<h2>Holding and replanning interact</h2><p>On the strict test set, the joint effect of holding and issuing a fresh plan was {100*dx:.1f} percentage points relative to adding their separate effects (task-bootstrap 95% interval {100*lo:.1f} to {100*hi:.1f}). The delayed-query control used a new camera observation after ordinary movement at exactly the same time. This comparison identifies the cost of combining those two actions on this motor.</p>")
    p=s['test']['all'];parts.append('<h2>Can the robot predict when a different action would help?</h2><p>Models fit real training returns and selected regularization on a separate layout. Held-out action choices were sealed before grading measured returns. Each row chooses between normal, half speed and holding, with the same planned ten-control query interval. The richer inputs include the complete 96-coordinate change in tangent and a mixed visual state. Each policy is scored on one real intervention per event. The companion pacing study deploys repeated decisions throughout complete episodes.</p>')
    parts.append('<table><tr><th>Observed inputs</th><th>Goals</th><th>Gain / loss vs source constant</th><th>Difference, 95% interval (pp)</th><th>Any-change AUROC</th></tr>')
    desc=dict(constant='Source-best constant',time_age='Time and plan age',task_time='Instruction, time and age',motion='Motion and queued action',turn_scalar='Signed and unsigned turn, rank and margin',turn_vector='Turn scalars plus all 96 turn coordinates',combined='Task, motion, full turn and mixed state')
    for name in METHODS:
        a=p['predictors'][name];m=a['menus']['same_calendar'];interval=m['task_bootstrap95'];iv='—'if interval is None else ' to '.join(f'{100*v:.1f}'for v in interval);auc=a['any_change_auc']
        parts.append(f"<tr><td>{desc[name]}</td><td>{m['goals']}/{p['n']}</td><td>{m['gains']} / {m['losses']}</td><td>{100*m['mean']:+.1f} [{iv}]</td><td>{auc:.3f}</td></tr>" if auc is not None else f"<tr><td>{desc[name]}</td><td>{m['goals']}/{p['n']}</td><td>{m['gains']} / {m['losses']}</td><td>{100*m['mean']:+.1f} [{iv}]</td><td>One class</td></tr>")
    parts.append('</table><p>The interval resamples instruction identities. A sensitive state can favor ordinary execution; predicting a trajectory difference and predicting a useful intervention address different questions.</p>')
    w=within['test']['any_change']
    if w['supported_resets']:
        a=w['methods']['combined'];b=w['methods']['task_time']
        parts.append(f"<p>Within the same physical scene, {w['ordered_pairs']} pairs of event times contained exactly one consequence-changing decision, across {w['supported_resets']} starts and {w['instructions']} instructions. Combined features ranked that event higher with mean concordance {a['within_reset_concordance']:.2f}; task and time scored {b['within_reset_concordance']:.2f}. Ties count half.</p>")
    add=robustness['test'];e=add['actuation_equivalent']
    parts.append(f"<p>{add['denominators']['raw_render_only']} additional events had identical native physics, complete applied controls and active plans, and the same measurements and mixed states at the cut, but a stored raw camera frame differed. Including those gives {e['n']} events and {e['any_different_terminal']} sensitivity cases. <a href='render_sensitivity.json'>Full sensitivity results</a>.</p>")
    geo=json.loads((ROOT/'paired_geometry.json').read_text())['test']['summary'];g=geo['same_age_time20'];parts.append('<h2>Do sharp events differ from quiet events on comparable starts?</h2>')
    if g['n']:
        a=g['any_difference'];parts.append(f"<p>At {g['n']} starts, the quiet and sharp forks have the same plan age and fall within 20 controls. Some treatment changed the goal at {a['sharp']} sharp and {a['quiet']} quiet events. Sharp alone changed at {a['greater']} starts; quiet alone at {a['less']}. Other registered starts remain in the full endpoint above.</p>")
    else:parts.append('<p>No same-age, within-20-control quiet/sharp pair met both predeclared rank cutoffs. The full-cohort table describes association across different decision times.</p>')
    ph=physical['test'];r=ph['learned_turn_vs_hand_turn_spearman_all_moving']
    if r is not None:parts.append(f"<p>The learned turn is measured in the plan-conditioned representation. Across {ph['physical_both_chords_over_1mm']} held-out events where both physical hand movements exceeded 1 mm, its rank correlation with the measured XYZ hand turn was {r:.2f}. <a href='physical_geometry.json'>Geometric diagnostics</a>.</p>")
    parts.append('<h2>The same instruction can need opposite actions</h2><p>Two training examples both required opening the top drawer and putting the bowl inside. At native tick 85 on layout 27, an event ranked in the quiet part of the embedding trajectory. Slowing the arm rescued the task, and the wrist then lifted the bowl. At tick 84 on layout 4, another quiet event had the opposite result: normal completed the task and slowing spoiled it. These deliberately selected source examples illustrate sign ambiguity; all registered cases are counted above. <a href="fit.html?case=goal_t03_i27_quiet">Watch the rescue</a> · <a href="fit.html?case=goal_t03_i04_quiet">Watch the lost goal</a>.</p>')
    parts.append('<h2>What was held out?</h2><p>Six short instructions recur on new layouts. Twelve new short instructions and all ten long instructions had no care-return training. The motor had earlier supervised experience with the short suite. Three event times per reset may coincide; the machine-readable results separately report unique reset/time pairs.</p>')
    style='body{max-width:1050px;margin:2rem auto;padding:0 1rem;font:17px/1.5 system-ui;color:#20342e}h1,h2{font-family:Georgia,serif;line-height:1.1}h1{font-size:2.7rem}h2{margin-top:2.5rem}p{max-width:85ch}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #bdc9c3;padding:.4rem;text-align:left}th{background:#e2e9e4}a{color:#056845}'
    (out/'results.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+style+'</style><main>'+''.join(parts)+'</main></html>')
if __name__=='__main__':build()
