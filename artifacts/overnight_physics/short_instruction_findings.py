"""Report motor- and clock-held-out instructions only after native data reconstruction."""
import json


def short_instruction_findings(root, sections, parts):
    base = root / "short_holdout"
    if not (base / "policy_release.json").is_file():
        return

    panel = base / "seed_panel_2"
    data = json.loads((panel / "scores.json").read_text())
    assert data["physical_rollouts"] == data["matched_raw_digests"] == 480
    assert data["cold_models"] == 12 and len(data["cross_exposure_start_mismatches"]) == 0
    arms = ["fixed_fixed", "direct_dynamic", "turn_dynamic", "turn_fixed"]
    rows = []
    for exposure in ("familiar", "unseen"):
        for suite in ("all", "spatial", "object", "goal"):
            result = [data["rates"][f"all/{exposure}/{suite}/{arm}"] for arm in arms]
            rows.append([exposure, suite, *[f"{v['success']}/{v['n']}" for v in result]])

    sections.append(dict(title="Do geometry and its motor generalize together to ordinary short instructions?",
        note="Two complementary training folds each contain five spatial, five object, and five goal instructions. Each motor starts from random weights and sees only its fifteen source instructions for 6,000 updates. Both seeds use the same native test layouts. The visual encoder is shared and may already have seen the instructions. Each geometry-trained motor also executes the identical fixed-six schedule as the fixed-trained motor. The readout below counts accepted native task goals.",
        head=["Motor exposure", "Task suite", "Fixed", "Direct gate", "Geometric timing", "Same geometric motor at fixed six"],
        rows=rows))
    if (root / "reader/instruction-transfer.html").is_file():
        parts.append(dict(name="Cold motor · watch a tomato sauce instruction lead to a milk lift", color="negative",
            text="Same instruction and physical starting state under geometric timing. Compare the motor trained on this task with its complement. The simulator identifies which object each hand actually lifts. The table partitions every matched trial by its furthest measured target interaction.",href="instruction-transfer.html"))
    from cold_goal_types import profile
    signature = profile(root)["groups"]
    labels = (("same_goal_clause","Same exact physical goal clause"),("same_subject_new_clause","Same movable subject, different goal"),("new_subject","Movable subject absent as a training target"),("fixture","Fixture instruction"))
    breakdown=[]
    for tag,label in labels:
        if f"turn_dynamic/unseen/{tag}" not in signature:continue
        a,b=(signature[f"turn_dynamic/{e}/{tag}"] for e in ("familiar","unseen"))
        breakdown.append([label,a["tasks"],f"{a['success']}/{a['n']}",f"{b['success']}/{b['n']}",b["target_lifts"] if tag!="fixture" else "—",b["wrong_without_target"] if tag!="fixture" else "—"])
    sections.append(dict(title="What physical aspect of the withheld instruction was new?", head=["Instruction relative to its training fold","Tasks","Geometric goals when included","Goals when held out","Target lifts held out","Other object lifted without target"],rows=breakdown,note="Evaluation-only grouping from the simulator’s exact physical goal predicates. Two spatial instructions can require identical terminal predicates while using different initial layouts and referring expressions for the target bowl. A new target may already appear as a distractor during training."))
    parts.append(dict(name="Instruction transfer · which goals and objects did source actions cover?",color="mixed",text="Compare task completion and named acquisition when the physical goal was already represented, only the required object was represented, or that object was never a source target. The score record lists all thirty actual instructions and native predicates.",href="../short_holdout/seed_panel_2/native_goal_types.json"))
    q = data["contrasts"]["all/unseen/turn_dynamic-direct_dynamic/success"]
    low, high = q["interval_pp"]
    parts.append(dict(name="Cold motors · inspect all short-instruction policies", color="mixed",
        text=f"All {data['physical_rollouts']} native trials were reconstructed from their traces. On motor-held-out instructions geometry versus the direct gate had {q['wins']} unique wins and {q['losses']} unique losses in {q['n']} paired executions. Task-level 95% interval {low:+.1f} to {high:+.1f} percentage points. The viewer compares actual videos, plan requests and physical state.",
        href="../short_holdout/seed_panel_2/viewer/index.html"))

