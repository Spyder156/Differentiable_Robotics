"""Register return from a learned recovery intention to ordinary action generation."""
import hashlib
import json
import sys
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    study=json.loads((root/"native/protocol.json").read_text())
    intent=json.loads((root/"native/intent/protocol.json").read_text())
    model=root/"native/intent/models/option11.pt"
    rows=[dict(r,split="source") for r in intent["calibration"]]
    target=[r for r in study["rows"] if r["split"]=="test"]
    tasks=sorted({r["task_name"] for r in target})
    modes=("nominal","offset_near","offset_far","slick","slip")
    rows.extend(r for r in target if study["layouts"]["test"].index(r["init"])==(tasks.index(r["task_name"])+modes.index(r["mode"]))%2)
    assert len(rows)==105
    spec=dict(rows=rows,exit_delays=[15,55],actor=sha(model),parent=sha(root/"native/intent/protocol.json"),
        entry="Enable the existing learned option at its recorded late opportunity for all arms. Recovery uses only learned model, actual images, current robot state, previous actions and instruction. The entry opportunity still uses the existing source-relative timing fallback.",
        choices="Keep the learned option active or let the original ACT resume issuing ordinary ordered action plans at the second or sixth regularly scheduled proposal after option entry. The option normally starts at a tick 5 mod 10, so these handoffs are +15/+55 ticks and use zero extra planning calls. A handoff consumes the actual recovered state and observation-history buffer. No state rewinding or task-specific contact test.",
        source="Both independent intention-calibration layouts, six enrolled instructions, five disturbances, 60 native starts. Fit two equally sized full-dimensional signed and direct exit heads, each with the fixed 3-seed 300-update source-return training protocol. All three physical alternatives share their executed prefix through the chosen handoff. Report source-best constant.",
        test="One of two target layouts per task and disturbance, parity chosen before opening persistent option target outcomes. All nine instructions and five conditions, 45 starts, one selector application per episode with two candidate exits. Preserve early terminations as unavailable opportunities in the denominator.",
        outcomes="Full-goal completion, paired rescues and spoils, reaching a 25mm held lift, call counts, task groups. Score after choices are frozen. Report no-option ACT as a separate comparator and true always-persistent, both fixed exits, both learned exits and hindsight ceiling. A causal estimate for the supplied late entry; freely chosen mode entry is evaluated separately in the main study.")
    folder=root/"handoff";folder.mkdir(exist_ok=True);p=folder/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==spec
    else:p.write_text(json.dumps(spec,indent=2)+"\n")
    print(sha(p))
if __name__=="__main__":main(Path(sys.argv[1]))
