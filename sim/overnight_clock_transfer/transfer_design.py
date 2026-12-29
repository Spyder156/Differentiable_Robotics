"""Withhold instructions only from clock fitting while preserving a capable frozen motor."""
import hashlib
import json
from pathlib import Path
import numpy as np

SEEDS=(11,22,33)
RULES=("fixed","turn","direct","turn_draw","direct_draw")
BASE=Path("/workspace/overnight_joint")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()


def atomic(p,d):
    t=p.with_suffix(".part");t.write_text(json.dumps(d,indent=2,sort_keys=True));t.replace(p)


def register(root):
    roster={};cases=[]
    for s in ("object","goal","spatial"):
        for t in range(10):
            ref=next(iter(sorted((BASE/"strong_native/stock_11_stock").glob(f"{s}_t{t:02}_i*.npz"))))
            with np.load(ref) as f:idx=int(f["task_index"]);name=str(f["task_name"])
            assert str(idx) not in roster;roster[str(idx)]=dict(suite=s,task=t,name=name,fold=t%2)
            cases.extend(dict(suite=s,task=t,init=i,fold=1-t%2,task_index=idx) for i in (4,24))
    assert len(roster)==30 and len(cases)==60
    weights={str(s):sha(BASE/"strong_source"/f"bidi_{s}.pt") for s in SEEDS}
    d=dict(tasks=roster,cases=cases,seeds=list(SEEDS),methods=list(RULES),motor_weights=weights,expected=900,
        code={p.name:sha(p) for p in sorted((root/"code").glob("*.py")) if p.name in ("transfer_design.py","transfer_fit.py","transfer_native.py","mixer.py","arclength.py")},
        split="Clock fitting and validation use only 15 familiar task identities in a fold. Each opposite fold has 15 other task identities including five in each LIBERO suite. Stock motors were task trained on all 30 familiar instructions and are frozen throughout. No native outcomes from these 60 test starts enter clock selection.",
        upstream="Released original INERTIA camera and three frozen 18k source-selected bidirectional ACT motors. Every timing rule in a given seed queries identical ACT parameters. The clock gets the same exterior image, measured robot state, previous actions, goal, remaining ordered commands and elapsed physical time.",
        training="For each legal complete 20-control demonstration block, price the actually predicted 20 ordered controls if a fresh frozen motor is called at phase 6,10 or 14. Fit turn and direct hazards to the expectation over these actual alternative motor errors, with 0.04 KL to uniform three-split mass. The clock sees only the observed prefix at each possible decision. No other-task statistics for clock scaling. Candidate lookup uses frozen ACT output at the observed decision tick.",
        selection="1200 AdamW steps per fold / seed / clock; select minimum expected normalized command error on source-validation tasks among updates 300,600,900,1200. Batch32; calls per full block exactly two. Source-draw controls use each trained clock's own validation phase frequencies and identical test uniforms at each eligible decision.",
        endpoints="Primary paired native whole-task geometry minus direct success on the 180 motor-seed and held-clock-instruction starts. Report fixed-ten and both own-source-duration draws, each task and seed, and planning calls including partial blocks. These are simulated clock-transfer tests on motor-familiar tasks, distinct from novel motor-task transfer.")
    p=root/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==d
    else:atomic(p,d)
    return d
