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
    q = data["contrasts"]["all/unseen/turn_dynamic-direct_dynamic/success"]
    low, high = q["interval_pp"]
    parts.append(dict(name="Cold motors · inspect all short-instruction policies", color="mixed",
        text=f"All {data['physical_rollouts']} native trials were reconstructed from their traces. On motor-held-out instructions geometry versus the direct gate had {q['wins']} unique wins and {q['losses']} unique losses in {q['n']} paired executions. Task-level 95% interval {low:+.1f} to {high:+.1f} percentage points. The viewer compares actual videos, plan requests and physical state.",
        href="../short_holdout/seed_panel_2/viewer/index.html"))

