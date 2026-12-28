"""Prospective source, controller, native cohort and estimand receipt."""
import argparse
import hashlib
import json
from pathlib import Path

ARMS = {"visible_turn": ("turn", True), "blind_turn": ("turn", False),
        "visible_direct": ("direct", True), "blind_direct": ("direct", False),
        "visible_signed": ("signed", True)}
SEEDS = (11,22,33)
MODES = ("learned","duration","fixed6")
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()

def save(path, data):
    path=Path(path);tmp=path.with_suffix(".part");tmp.write_text(json.dumps(data,indent=1,allow_nan=False));tmp.replace(path)

def register(root):
    root=Path(root)
    for f in ("locks","models","native","logs","source"): (root/f).mkdir(parents=True,exist_ok=True)
    assets = {str(p.relative_to(root)):sha(p) for p in (root/"code").glob("*.py")}
    shared = [root.parent/"actor"/f for f in ("actor.py","data.py","native.py","register.py")]
    shared += [root.parent/"code"/f for f in ("joint.py","native_joint.py")]
    for s in SEEDS: shared.extend([root.parent/"models"/f"fixed_{s}.pt",root.parent/"locks"/f"fixed_{s}.json"])
    shared.extend([root.parent/"protocol.json",root.parent/"data/multichunk/cache/manifest.json",
                   root.parent/"inputs/text_clip.npz",root.parent/"camera_parity.json"])
    dependencies={str(p.relative_to(root.parent)):sha(p) for p in shared}
    roster=[dict(suite=s,task=t,init=i) for s in ("spatial","object","goal","10") for t in range(10) for i in (19,44)]
    spec=dict(arms=ARMS,seeds=SEEDS,modes=MODES,extra={"visible_signed":["no_alignment"]},reference="frozen_fixed6",
              cases=roster,steps=2200,batch=16,checks=[550,1100,1650,2200],seed_start="same fixed_XX checkpoint across five adaptations per seed",
              source="Learn on all valid contiguous 12-sample expert blocks beginning at episode tick 0 modulo 12. Whole existing source-only cases; original validation-only checkpoint selection. Give each model the same batches, optimizer, optional phases 2/4/6/8 and forced second call at 10. Measured expert past commands and state are real. Each candidate's predicted original proposal is counterfactual on these fixed demonstration observations. Actual policy-driven observations and applied controls are used at deployment.",
              mask="Project the current block's concrete ten-command ACT output through its native clip and binary gripper conversion. Mask consumed slots, remaining duration explicit in all arms. Blind models zero only the command values after source normalization, preserving slot positions, age, absence and capacity. No active proposal at the block's first issue. All mixers are bidirectional over the already observed eight-frame history.",
              score="Exact expected imitation cost over five alternative ordered motor plans + .18 uniformly weighted ordered cost + .05 squared Euclidean error forecasting full signed turn. All five arms train the same goal, active-plan, age and 2304-dimensional expected-turn machinery. The prediction uses a fresh causal previous-prefix pass. Visible signed uses half the norm of realized minus expected tangent difference. Removing alignment replaces the minus twice dot product term by zero while preserving both norms, same weights and schedule menu.",
              selection="Lowest expected ordered source-validation cost from four fixed steps; validation means of the five first-span probabilities supply age-conditional duration hazards. Apply exactly the same per-phase uniform draws for learned/duration and across arms, independent of trajectory. Whole finite 12-tick blocks have exactly two calls. Distinguish incomplete blocks and report observed calls, spans and relation to native task success.",
              outcomes="Primary paired binary native whole-task success in all ten LIBERO-10 tasks on 19/44 and all 30 source-domain instructions separately. Describe zero headroom/floor. Compare visible vs blind for each rule, signed vs magnitude and direct, the same motor with its own validation duration/uniform draws or fixed6, and original fixed6. Three seeds averaged inside each task/init. Task-cluster bootstrap 5000 with paired conditions intact. An exploratory study designed after earlier native results; new initial states do not imply released camera/motor pretraining exclusion.",
              enrollment="Two new native starts 19/44 across all 40 tasks, disjoint from original anchored, renewal and strong native cohorts. No native task result selects a checkpoint. Native goal is the simulator's recorded final predicate conjunction.",
              code=assets,shared=dependencies,anchor=sha(root.parent/"protocol.json"))
    path=root/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(spec))
    else:save(path,spec)
    print("registered",len(roster),"paired physical states",sha(path),flush=True)
    return spec

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);register(p.parse_args().root)

