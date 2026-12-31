"""Publish the entire primary study independently of any separately embargoed extension."""
import argparse
import json
from pathlib import Path
import time
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put
from attention_rollout_reader import main as reader
from attention_rollout_figure import figure
from attention_rollout_score import PRIMARY


def load(p):return json.loads(p.read_text())


def main():
    needed=[NATIVE/'scores/contrasts.json',NATIVE/'scores/live/calendar_audit.json',NATIVE/'scores/fixed8_reproduction.json',NATIVE/'sentinel_same_device.json']
    needed += [NATIVE/'forks'/s/'sensor_replay.json' for s in ('fit','validation','test')]
    needed += [NATIVE/'scores'/s/'verified.json' for s in PRIMARY]
    if not all(p.is_file() for p in needed):return False
    if (NATIVE/'primary_verified.json').exists():return True
    arms={}
    for name in PRIMARY:arms.update(load(NATIVE/'scores'/name/'arms.json'))
    contrasts=load(NATIVE/'scores/contrasts.json')
    pages=reader();figure()
    rows=['# Native attention results','',
          'The comparison uses 44 held instruction/layout combinations from 12 short instructions and 10 long instructions, sampled twice each. The learned refiners used action targets from 18 other instructions. The released π0.5 foundation policy has prior LIBERO exposure. Each entry below is an actual native trajectory graded with the official task success predicate.','',
          '| Policy | Goals / held starts | π calls | Motor passes | Additional inspections | π calls / 100 controls |',
          '|---|---:|---:|---:|---:|---:|']
    labels=[('stock','Original π0.5, fixed8')]
    labels += [(f'{fam}{d}_s11',label+f', {d} deployed pass'+('es' if d==2 else '')) for fam,label in [('one','Trained for one pass'),('two','Trained for two passes'),('shared','Joint one- and two-pass objective')] for d in (1,2)]
    labels += [(f'fixed{q}',f'One-pass motor, query every {q} controls') for q in (5,8,10)]
    labels += [(name+'_'+target,n+' / '+label) for target,label in [('refresh','fresh π query'),('extra_pass','cached second pass')] for name,n in [('schedule','Scheduled'),('direct','Direct state'),('turn','Signed turn')]]
    for key,label in labels:
        r=arms[key+'/held'];rows.append(f"| {label} | {r['goals']} / {r['n']} | {r['pi_calls']} | {r['passes']} | {r['inspections']} | {r['pi_per100']:.2f} |")
    rows.extend(['','## Paired comparisons','',
                 'Intervals resample whole instructions and keep their two layouts together. Gains and losses count matched initial states with different official terminal outcomes.','',
                 '| Comparison | Goals | Gains / losses | Change in success (95% instruction-cluster interval) |','|---|---:|---:|---:|'])
    for a,b in [('two2_s11','two1_s11'),('shared2_s11','shared1_s11'),('two2_s11','stock'),('turn_refresh','direct_refresh'),('turn_refresh','schedule_refresh'),('turn_extra_pass','direct_extra_pass'),('turn_extra_pass','schedule_extra_pass'),('fixed10','fixed5')]:
        r=contrasts[a+'__minus__'+b]['held'];lo,hi=r['task_cluster_95']
        rows.append(f"| {a} versus {b} | {r['left_goals']} versus {r['right_goals']} / {r['n']} | {r['gains']} / {r['losses']} | {100*r['estimate']:+.1f} pp ({100*lo:+.1f} to {100*hi:+.1f}) |")
    rows.extend(['','## Single-decision native evidence','',
                 '| Split | Enrolled | Reached with matching physical prefixes | Carry goals | Second-pass goals | Fresh-query goals | Any different result on a matched prefix |','|---|---:|---:|---:|---:|---:|---:|'])
    for s in ('fit','validation','test'):
        items=load(NATIVE/'forks'/s/'rewards.json');strict=[a for a in items if a['strict'] and a['reached']]
        y={arm:sum(r['arms'][arm]['goal'] for r in strict) for arm in ('carry','extra_pass','refresh')}
        var=sum(len({v['goal'] for v in r['arms'].values()})>1 for r in strict)
        rows.append(f"| {s} | {len(items)} | {len(strict)} | {y['carry']} | {y['extra_pass']} | {y['refresh']} | {var} |")
    rows.extend(['','All repeated selectors pay four current inspections and choose one additional operation per completed forty-control block. Early termination changes the observed cost per hundred controls and contributes its actual costs. The cached computation uses the original plan query; a fresh π call consumes both current images, current robot state and instruction.','',
                 'All nominal fitting and calibration state histories, withheld branches and independent motor repeats are present in the archive. A second same-device stock trajectory reproduced the full 73-control photometric, command, state and plan history byte for byte. The earlier cross-device stock sentinel had matching initial images, measured robot state, outcome and duration, with a maximum absolute first-proposal difference of 0.001953.','',
                 '[Synchronized camera replay](reader/index.html) · [All paired comparisons](scores/contrasts.json) · [Native compute figure](reader/native-compute.pdf) · [Prospective registrations](protocol.json)'])
    rep=load(NATIVE/'scores/fixed8_reproduction.json')
    rows.extend(['',f"Two independent executions of the same one-pass two-trained policy at fixed8 agreed on the complete camera, robot, action, plan and terminal streams on {rep['fully_identical']} of {rep['total']} held starts. The official endpoint agreed on {rep['per_field']['goal']}/{rep['total']}. [All independent repeats](scores/fixed8_reproduction.json)"])
    result=NATIVE/'NATIVE_RESULTS.md'
    result.write_text('\n'.join(rows)+'\n')
    counts={s:load(NATIVE/'scores'/s/'verified.json')['physical_trajectories'] for s in PRIMARY}
    counts.update({s:load(NATIVE/'forks'/s/'verified.json')['physical_futures'] for s in ('fit','validation','test')})
    put(NATIVE/'primary_verified.json',dict(physical_efficacy_trajectories=sum(counts.values()),by_stage=counts,additional_sentinel_repetitions=2,
        published_proofs={str(p.relative_to(NATIVE)):digest(p.read_bytes()) for p in needed},results=digest(result.read_bytes()),reader=str(pages.relative_to(NATIVE))))
    return True


if __name__=='__main__':
    while not main():time.sleep(30)
