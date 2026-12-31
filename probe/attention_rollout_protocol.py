"""Freeze exhaustive native branch and whole-policy comparisons before first outcome."""
import hashlib
import json
from pathlib import Path
from itertools import product

NATIVE=Path('/media/raghav/HardDrive1/ActionTokenisation/attention_motor/native')
SHORT=('spatial','object','goal')
TASKS=[(s,t) for t in range(10) for s in (*SHORT,'10')]
SOURCE=[(s,t) for s,t in TASKS if s!='10' and t<6]
HELD=[(s,t) for s,t in TASKS if (s,t) not in SOURCE]

def digest(data):return hashlib.sha256(data).hexdigest()
def stable(key):return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],'little')
def dumps(obj):return (json.dumps(obj,indent=2,sort_keys=True)+'\n').encode()
def cases(tasks,layouts):return [dict(id=f'{s}_t{t:02d}_i{i:02d}',suite=s,task=t,layout=i,exposure='held' if (s,t)in HELD else 'source')for i in layouts for s,t in tasks]
def fork_cases(tasks,layouts,strata):
    out=[]
    for c in cases(tasks,layouts):
        for band in range(strata):
            # A fixed physical opportunity, independent of score, contacts, gripper or outcome.
            k=(2,7,12)[band]+stable(('candidate',c['id'],band))%4
            out.append(dict(c,id=c['id']+f'_b{band}',physical=c['id'],band=band,fork=8*k+4))
    return out

def freeze():
    study=dict(source=SOURCE,held=HELD,whole=cases(TASKS,[28,45]),
        seedgrid=[f'{family}{depth}_s11' for family in ('one','two')for depth in (1,2)],
        seed_repeats=cases([(s,t)for s,t in TASKS if t in (0,7)],[28,45]),extra_seeds=[22,33],
        forks={'fit':fork_cases(SOURCE,[4,14],3),'validation':fork_cases(SOURCE,[26],3),'test':fork_cases(HELD,[28,45],2)},
        branch_arms=['carry','extra_pass','refresh'],live=cases(HELD,[28,45]),
        live_conditions=[f'{method}_{target}'for method in ('schedule','direct','turn') for target in ('refresh','extra_pass')],
        fixed_budget=['fixed5','fixed8','fixed10'],gate_source='two-trained seed11, first attention pass during normal fixed8 execution; full paid-call/noise/input logs. True whole terminal reward for each alternative. For fork clocks use last 3 arrived sensor times plus actual active candidate at t, no new motor proposal. Extra attention finishes the cached representations of original paid launch; charged new recurrence, apply remaining 4 held action slots. Immediate refresh pays official proposer at current t, runs one refiner pass, consumes first4; all return to regular fixed8 at next original calendar boundary. Carry incurs no new motor computation apart from strictly common feature inspection. Rate subcases are genuine physical trajectories, early termination counted. All alternatives censored identically when no event reached; retained in enrolled estimand.',
        repeated='Fixed10 regular launch at 0,10,...; one extra event at first positive score over source-validation price at 4,14,24 or mandatory34 in every complete40 (calendar restarts next block). Fixed comparator picks14. Actual extra plan means 5 genuine π calls/40 and 5 one-pass refines; actual extra recurrence means 4 π calls/40,4 launch passes and 1 cached second pass. Eligible current inspection is paid and recorded for all methods, including fixed, until an event was chosen. Every held plan is at most ten native actions.',
        fixed_curve='Deploy the same source-selected two-trained seed11 first pass and actual fixed5/8/10 query schedules on all44 held starts. Counts do not conflate inspection/refinement passes with official calls.',
        posture='Strict original LIBERO sim default fixed initial state, native step horizons spatial220/object280/goal300/10=520 at20Hz. Fresh reset every run, standard t=0 after10 settling no-ops. Exterior and wrist are canonical 256x256 RGB rotated by native server, q eight measured state. Official model transforms to224, runs common independent per-physical-start/tick official noise. Commands applied as generated float7, no simulator labels, object pose or success used at inference. Refiner causal 3x2 RGB64 with q + previous increment, external instruction only to π, ten ordered corrective outputs. The released stock actor may have previously trained on these instructions.',
        terminal='Native done + LIBERO official success, complete every enrolled start, physical and camera digests and consumed plan noise audited. Each fixed curve or supplementary inherits same initialized physical states. Task-cluster paired uncertainty including ties, per-suite reported. Layouts new to these learned refiner native tests, historical LIBERO use possible.',
        censor='Unreached cases retained in all-enrolled denominators with actually recorded terminal rewards. Primary exact-fork sensitivity checks both images, measured state, actual commands before fork, launch plan and native physics; keep all entered cases and flag any drift.')
    NATIVE.mkdir(exist_ok=True,parents=True);p=NATIVE/'protocol.json';buf=dumps(study)
    if p.exists():assert p.read_bytes()==buf
    else:p.write_bytes(buf)
    print(digest(buf),{k:len(v)for k,v in study['forks'].items()});return study
if __name__=='__main__':freeze()
