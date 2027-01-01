"""Summarize the matched action-history restriction from immutable numeric outputs."""
import hashlib
import json
import html
import os
from train_no_prior_figure import render
from datetime import datetime, timezone
from pathlib import Path
import sys

root = Path(sys.argv[1])
base = root/'no_prior'
load = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
receipt = load(base/'readout_complete.json')
for name, target in receipt['files'].items():
    assert digest(base/name) == target, name
locks = load(base/'selected.json')
for key, value in locks['weights'].items():
    assert digest(base/'models'/f'{key}_1800.pt') == value
features = load(base/'features.ready.json')['files']
assert len(features) == 1314
for eid, value in features.items():
    assert digest(base/'features'/f'ep{eid}.npz') == value
sensor = load(base/'sensor_scores.json')
long = load(base/'long_scores.json')
assert (long['episodes'],long['tasks']) == (379,10)
assert len(sensor['tasks']) == 28

def row(label, a, b):
    return '<tr><th>'+label+'</th>'+''.join(f'<td>{x:.4f}</td><td>{100*y:.2f}%</td>' for x,y in (a[:2],b[:2]))+'</tr>'

table = row('Familiar · full observation',sensor['normal']['1111']['mean'],sensor['removed']['1111']['mean'])
for label, key in [('Hold both camera views at issue','0111'),('Hold arm pose','1011'),('Hold both finger positions','1101'),('Hold previous command','1110')]:
    table += row(label,sensor['normal'][key]['mean'],sensor['removed'][key]['mean'])
table += row('All ten excluded long tasks',long['mean']['normal'],long['mean']['removed'])
native = root/'native/no_prior/verified.json'
render(base)
body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Does the previous command substitute for observation?</title>
<style>body{{margin:5vh auto;padding:1.2rem;max-width:58rem;font:18px/1.5 system-ui;color:#152f3b}}h1{{line-height:1.12;font-size:clamp(2rem,5vw,3.5rem)}}table{{border-collapse:collapse;font-size:clamp(.7rem,2vw,1rem);width:100%}}th,td{{border-bottom:1px solid #ccd8d6;padding:.5rem;text-align:right}}th:first-child{{text-align:left}}a{{color:#096768}}</style>
<main><h1>Does the previous command substitute for observation?</h1>
<p>Two robot motors started from the same mature weights for each of three training seeds. Both continued for 1,800 updates on identical demonstration windows and launch schedules. One received the last seven applied command values. The other received zeros in their place beginning before the stereo camera attention. Both still received the measured pose and finger positions.</p>
<figure style="margin:1em 0"><img src="matched_sensor_evidence.png" alt="Paired task comparison of the sensor interventions and per-instruction MAE on ten long tasks" style="width:100%;height:auto"><figcaption>Left, change from all measurements live across 28 familiar instructions, with paired 95% instruction-resampling intervals. Right, all 379 excluded demonstrations aggregated by instruction and averaged over three training seeds. <a href="matched_sensor_evidence.pdf">Download figure</a></figcaption></figure><h2>Tracking the demonstrated action</h2><p>The table reports absolute normalized arm-command error and the percentage of incorrect gripper signs. Each instruction counts equally. In the familiar set, selected signals were held at their observed opening values for the remainder of each fixed ten-control chunk. The issued intention and pre-opening observations were preserved.</p>
<table><thead><tr><th></th><th colspan="2">Previous command available</th><th colspan="2">Previous command removed</th></tr><tr><th>Held expert observations</th><th>Arm MAE</th><th>Gripper error</th><th>Arm MAE</th><th>Gripper error</th></tr></thead><tbody>{table}</tbody></table>
<p>The familiar test includes 131 episodes from 28 instructions. The long-task test includes all 379 demonstrations from ten instructions excluded from new training and selection. In both tests the robot receives the demonstrated state at each tick. The camera backbone and state encoder retain their pretrained weights. The temporal mixer, intention issuer and motor were retrained. Physically advancing the robot under its own predicted movement is a separate test.</p>
<p><a href="sensor_scores.json">All 16 sensor conditions with paired instruction intervals</a> · <a href="long_scores.json">Long-task trial results</a> · <a href="cohort_amendment.json">Physical evaluation roster</a> · <a href="../native/no_prior/roster.json">Native trial design</a> · <a href="selected.json">Frozen checkpoint identities</a></p></main></html>"""
if native.is_file():
    from train_no_prior_native import score
    outcomes=score(root)
    (base/'native_scores.json').write_text(json.dumps(outcomes,indent=2)+'\n')
    n,m=outcomes['goals']
    low,high=outcomes['paired_instruction_ci95']
    jointlow,jointhigh=outcomes['paired_task_seed_ci95']
    table=''.join(f'<tr><th>{html.escape(k)}</th><td>{v[0]}/12</td><td>{v[1]}/12</td></tr>' for k,v in outcomes['by_suite'].items())
    live=f'<h2>Autonomous task completion</h2><p>With its own previous command, the motor completed {n}/48 goals. The refit with that input removed completed {m}/48. The paired difference was {100*outcomes["removed_minus_normal"]:+.1f} percentage points, with a 95% interval of [{100*jointlow:+.1f}, {100*jointhigh:+.1f}] when instructions and training seeds are both resampled. Conditioning on these three fitted seeds and resampling instructions alone gives [{100*low:+.1f}, {100*high:+.1f}]. Each training seed was deployed from the same sixteen physical starts, spread over eight instructions and two layouts. Each policy launched every ten controls.</p><table><tr><th>Suite</th><th>Prior available</th><th>Prior removed</th></tr>{table}</table><p><a href="native_scores.json">Paired task totals and independent physical checks</a></p>'
    body=body.replace('</main>',live+'</main>')
(base/'index.html').write_text(body)
info = dict(utc=datetime.now(timezone.utc).isoformat(), source_episodes=1183, held_familiar=131, excluded_long=379,
            weights=locks['weights'], matched_training_windows_and_schedules=True, sensor_conditions=16,
            measured_previous_command_invariance='all eight removal comparisons exact across all source-held tasks and fits',
            manifest=digest(base/'producer.sha256'), manifest_files=len((base/'producer.sha256').read_text().splitlines()),
            figure=digest(base/'matched_sensor_evidence.png'), readout=digest(base/'readout_complete.json'), reader=digest(base/'index.html'), native_receipt='native/no_prior/verified.json')
# All producer-side fitting and verification is closed here. Native runs have an independent checkout and receipt.
for name in ('model_verified.json',):
    tmp=(base/name).with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(info,indent=2)+'\n');tmp.replace(base/name)
if native.is_file():
    info['paired_native_scores']=digest(base/'native_scores.json')
    info['native_sha256']=digest(native)
    if (base/'online_mask_parity.json').exists(): info['online_mask_check_sha256']=digest(base/'online_mask_parity.json')
    info['native_coverage']=load(native)
    tmp=root/f'extra.archived.{os.getpid()}.part';tmp.write_text(json.dumps(info,indent=2)+'\n');tmp.replace(root/'extra.archived.json')
