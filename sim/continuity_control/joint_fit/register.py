"""Freeze training, independent physical starts, query budgets and matched comparators."""
from pathlib import Path
import hashlib
import json
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def register(root):
    s=root/"joint_fit";tasks=[(suite,t)for t in (0,2,5,8)for suite in ("spatial","object")]
    tasks += [("goal",t) for t in range(10)]
    cases=[dict(seed=seed,suite=suite,task=t,init=i,roster="primary")for seed in (11,22)for suite,t in tasks for i in (16,41)]
    cases += [dict(seed=seed,suite="goal",task=0,init=i,roster="drawer_supplement")for seed in (11,22)for i in (3,11,23,37)]
    d=dict(cases=cases,conditions=["trained_ema_ema","trained_ema_raw","trained_raw_raw","original_ema_ema","original_ema_raw"],modes=["ema_ema","ema_raw","raw_raw"],seeds=[11,22],steps=18000,checkpoints=[4500,9000,13500,18000],batch=80,
           source_design=json.loads((root/"adaptive/source.json").read_text())["source_design"],
           code={k:sha(s/"code"/k) for k in ("fit.py","train_actor.py","register.py")},actor=sha(root/"inputs/policy.py"),
           setup="A source-only 120-step throughput pilot used no test cases or held-out validation scores. All three modes share the same 5.36M ACT, initialization per seed, ordered source task-independent minibatch indices, copied posterior noise in both stream readings, source global q/a normalization, optimizer, precision, full steps and evaluation schedule. Actor weights trained from scratch; DINO and source PCA fixed. Original single-stream motor references were independently trained in the earlier study. The original objective of ordered 20-step normalized L1 commands, .12 future-proprio prediction weight and .025 KL is preserved. Supervise the six pose/arm variables from the arm stream, the two measured finger joints and binary-command coordinate from the jaw stream. Compute both views for all training and deployment treatments. Raw/EMA are the identical causal camera streams used in prior studies.",
           trainer="Across all 1183 in-source demonstrations, draw each batch of 80 tick starts uniformly, permit tails with valid-step masks, pad six-observation past within episode. 18000 AdamW updates from .00035 to .00018 after 12000 steps, weight decay .0003 and gradient norm clamp 3. Same BF16 autocast as original. Full validation evaluates every 31st step across the full reserved 131 episodes, selects one of four equal-spaced checkpoints solely by action L1; task test never enters selection.",
           native="Both seeds use same two newly reserved initial states 16/41 on all 18 registered familiar tasks; four additional state IDs on the named drawer-only goal are supplemental. All five arms generate two real proposals per ten controls and execute the first ten ordered controls. Shared weights and common causal state for both plan views in each arm. Scene, task instruction, measured robot state, previous applied command only. Hidden geometry and goals are collected after terminating. Include all attempted trajectories, all discordant successes by seed and task, target/fixture eligibility; report BDDL drawer-only, drawer+manipulation and other tasks separately. Primary comparisons trained split vs each trained homogeneous, separately by seed, and vs frozen zero-shot split. Equal task weight and task-cluster uncertainty; secondary untouched homogeneous, action convergence and strict collective exact reset audit. Source-policy success is measured using official native terminal predicate. The native wrapper, recorder and selected checkpoints are sealed before rollout.")
    p=s/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==d
    else:p.write_text(json.dumps(d,indent=2)+"\n")

if __name__=="__main__":
    register(Path(sys.argv[1]))
