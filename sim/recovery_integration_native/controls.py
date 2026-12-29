"""Seal budget-matched phase restart and newly trained motor deployments before target grades."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def register(root):
    parent=json.loads((root/"protocol.json").read_text())
    test=[r for r in parent["rows"] if r["split"]=="test"]
    tasks=sorted({r["task_name"]for r in test})
    modes=["nominal","offset_near","offset_far","slick","slip"]
    layouts=parent["layouts"]["test"]
    stale=[r["id"]for r in test if r["init"]==layouts[(tasks.index(r["task_name"])+modes.index(r["mode"]))%2]]
    assert len(stale)==45
    spec=dict(protocol=sha(root/"protocol.json"),stale_cases=stale,stale_arms=["early_stale","late_stale"],
       stale="At the same exact primary opportunity restart with commands 0:5 of the already issued carry proposal. Resume ordinary ten-step cadence at the same next nominal boundary.",
       planned_native=list(r["id"]for r in test),trained_seeds=[11,22,33],seed_priority=[11,22,33],
       motor_fixed=["ordinary","corrected"],
       same_corrected_seed11=["fixed","signed","direct","always_early","always_late"],
       eligibility="Fresh candidate opportunities follow the actuator's own committed plan plus source-time deadline on the registered task. Intervention emits at most one new proposal. Ineligible starts are retained.",
       timing_information="The gate reads only observed camera embeddings, time, language, proprioception, previous actually applied commands and the last already-issued action plan. Used at early then late unless early already fired.",
       comparison="Paired common official initializations and physical manipulations across motors. No reuse of primary target endpoint to select fitted ACT weights or gates. Primary count 90 total test histories. Coverage beyond the first seed is attempted in fixed order.")
    out=root/"controls_protocol.json"
    if out.exists():assert json.loads(out.read_text())==spec
    else:out.write_text(json.dumps(spec,indent=2)+"\n")
    print(sha(out))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);register(p.parse_args().root)
