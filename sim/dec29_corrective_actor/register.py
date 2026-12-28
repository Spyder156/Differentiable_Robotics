"""Freeze source visits, paired label resources and nominal deployment before collection."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

SEEDS=(11,22,33)
KINDS=('fixed','direct','geometry')
FAMILIES=('expert','corrective')
SUITES=('spatial','object','goal')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):
    path=Path(path);p=path.with_suffix('.part');p.write_text(json.dumps(data,indent=2,allow_nan=False));p.replace(path)
def register(root,cold):
    source=[dict(suite=s,task=0,init=i,split=sp) for sp,ids in [('source',(3,14,25,36)),('validation',(42,))]for i in ids for s in SUITES]
    tests=[dict(suite=s,task=t,init=i,seeds=list(SEEDS) if i==23 else [11]) for i in (23,46) for s,t in [(s,0)for s in SUITES]+[('10',0),('10',4)]]
    inputs={n:sha(root/'teacher'/n)for n in ['predictive_11.pt','predictive.pt','projections.npz','teacher_policy.py','native_anchor.py','straight_runtime.py','straight_model.py']}
    inputs.update({f'coverage_{seed}':sha(cold/'models'/f'full_coverage_{seed}.pt')for seed in SEEDS})
    inputs.update({f'cold_{n}':sha(cold/'code'/n)for n in ('native.py','study.py','grasp_state.py','sim_server.py','sim_client.py')})
    design=dict(source=source,test=tests,files=inputs,fit_seeds=SEEDS,clocks=KINDS,source_policy='Seed 11 predictive ACT. On teacher segments, execute the current ordered native plan for ten actions, resetting its plan at teacher takeover. On all visited states, query its fresh 20-action plan AND record previous actually issued native arm and gripper command. Teacher receives actual student history on visits following a cold step. No environment coordinates or render internals enter policies.',
            collection='Each initial state is rerun in two branches. Expert follows ACT at every step. Mixed begins under ACT, then executes the frozen seed11 coverage motor under the fixed clock for 16 consecutive actions in each group of 72, starting at t=16 plus 5*(source init modulo 3). Other ticks execute ACT; each transition from student to expert triggers a genuine new query. Stop at native success or native horizon. Keep every branch.',
            fit='From each group take exactly min(48, eligible expert windows, eligible corrected windows) distinct windows in each arm. Every 24-tick target action in an eligible window was actually applied by the teacher, never by the student. Corrected windows must contain a takeover or start within 24 steps of one. Reserve half the corrected-training samples for paired expert demonstrations; match control by using separate expert windows from same group. Window length, group counts, batch indices, cloned checkpoint, optimizer and optimization steps identical across data arms, plus same weight of dense fresh ordered ACT supervision for the first 18 actions of each issued token. Source and validation layouts disjoint; evaluation labels unused. Training loss stratifies arm vs gripper (6 arm dimensions, one separately weighted gripper); goal is downstream deployment.',
            deploy='Matched exactly two launches each full 24 controls; fixed=0,12; geometric and scalar read original implementation, second launch in 6..18. Existing trained full2304 motor initialization; visual history, task CLIP, current EE and finger state, preceding issued 7D command. Native completion on fresh initial states, standard simulator thresholds/horizons; source nominal and held-out language-task results separately. Teacher and cold fixed on every new physical start, all six trained methods on every test with their assigned fit seeds. Hash starting full simulation, wrist, exterior and state. Scores paired across conditions at same physical start. Three source identities and two held-out task identities are the unit of scope.',
            budget=dict(source_pairs=15,source_train_groups=12,source_val_groups=3,min_window_ticks=24,max_windows_per_group=48,updates=280,batch=32,optimizer_lr=.00018,training_seeds=SEEDS),output='Continuation of pretrained weights on new source rollouts, yielding three fits per cell of an equal-resource 2x3 comparison. Prior actor demonstration training may overlap the task distribution or older simulator layouts. New collection/validation/test init keys are distinct; withheld tasks belong to LIBERO10.')
    out=root/'protocol.json'
    if out.exists():assert json.loads(out.read_text())==json.loads(json.dumps(design))
    else:write(out,design)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cold',type=Path);a=p.parse_args();register(a.root,a.cold)
