"""Compare both independent fits and the frozen retry rules on the same 54 scenes."""
import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import torch
from source import read, sha
from timing import Gate


GROUPS = {"all": "All instructions", "previously_supervised": "Four originally taught",
          "newly_supervised": "Two newly taught", "withheld": "Three withheld"}
MOTORS = {"late_original": "Original 55", "late_supported": "91 on four instructions",
          "late_expanded": "91 on six instructions"}


def table(headings, rows):
    header = "".join(f"<th>{escape(str(h))}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def repeated_choices(root, initial, second, original_decisions):
    checkpoint = torch.load(root / "native/intent/gates/gates.pt", weights_only=True, map_location="cpu")
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    heads = {}
    for kind in ("signed", "direct"):
        heads[kind] = []
        for params in checkpoint["models"]["learned_option"][kind]:
            gate = Gate(kind, checkpoint["norm"]).eval()
            gate.load_state_dict(params)
            heads[kind].append(gate)
    counts = read(root / "native/intent/instruction_lookup_lock.json")["task_success_counts"]
    replicates = {}
    equal = 0
    equal_choices = 0
    for row in read(initial / "protocol.json")["target"]:
        case = row["id"]
        filename = Path("test/features") / (case + ".npz")
        with np.load(initial / filename) as a, np.load(second / filename) as b:
            keys = ("available", "times", "queue", "emission", "age", "language")
            equal += int(all(np.array_equal(a[k], b[k]) for k in keys))
            args = [torch.from_numpy(b[k][1:2]).float() for k in ("emission", "queue", "age")]
            args.append(torch.from_numpy(b["language"][None]).float())
            available = bool(b["available"][1])
        with torch.inference_mode():
            scores = {k: float(torch.stack([model(*args) for model in group]).mean()) for k, group in heads.items()}
        votes = {k: available and v > 0 for k, v in scores.items()}
        source = counts.get(row["meta"]["instruction"], counts["*"])
        votes["instruction"] = available and source[2] > source[0]
        equal_choices += int(votes == original_decisions[case]["choices"])
        replicates[case] = dict(choices=votes, scores=scores)
    return replicates, dict(equal_features=equal, equal_choices=equal_choices, cases=len(replicates))


def main(root):
    initial = root / "coverage"
    second = root / "coverage_seed22"
    first_cases = read(initial / "timing_decisions.json")
    repeat_cases, audited = repeated_choices(root, initial, second, first_cases)
    cadence_rows, policy_rows, results = [], [], {}
    for seed, folder, cases in ((11, initial, first_cases), (22, second, repeat_cases)):
        data = read(folder / "summary.json")
        results[seed] = {}
        for key, label in GROUPS.items():
            p = data["panels"][key]
            cadence_rows.append([seed, label, p["n"], p["goal"]["carry"], *[p["goal"][m] for m in MOTORS]])
        for motor, label in MOTORS.items():
            policy = {}
            for gate in ("signed", "direct", "instruction"):
                entries = 0
                pairs = []
                for row in data["rows"]:
                    enter = cases[row["id"]]["choices"][gate]
                    base = row["arms"]["carry"]["goal"]
                    outcome = row["arms"][motor if enter else "carry"]["goal"]
                    entries += int(enter)
                    pairs.append((base, outcome))
                gained = sum(y > x for x, y in pairs)
                lost = sum(y < x for x, y in pairs)
                policy[gate] = dict(goal=sum(y for _, y in pairs), entries=entries, gained=gained, lost=lost)
            results[seed][motor] = policy
            policy_rows.append([seed, label, *[f"{v['goal']} ({v['gained']} gained, {v['lost']} lost)" for v in policy.values()]])
    parity = read(second / "ordinary_parity.json")
    out = root / "reader/coverage-comparison"
    out.mkdir(parents=True, exist_ok=True)
    full = dict(policies=results, repeat_choices=repeat_cases, ordinary_parity=parity, feature_parity=audited,
                source_gate=sha(root / "native/intent/gates/gates.pt"),
                source_registration=sha(second / "registration.json"))
    (out / "results.json").write_text(json.dumps(full, indent=2) + "\n")
    (second / "timing_summary.json").write_text(json.dumps(full, indent=2) + "\n")
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Does recovery teaching transfer?</title><style>
    body{font:16px/1.55 system-ui,sans-serif;color:#18332c;background:#f7faf8;margin:0 auto;max-width:1100px;padding:clamp(18px,4vw,54px)}h1,h2{line-height:1.13}h1{font-size:clamp(32px,5vw,55px)}h2{margin-top:36px}table{width:100%;border-collapse:collapse;background:white;font-size:clamp(12px,1.45vw,16px)}th,td{padding:9px 7px;text-align:left;border-bottom:1px solid #ccdcd5}th{background:#e4eee9}a{color:#006857}</style>
    <a href="../index.html">← Study</a><h1>Does broader recovery teaching transfer?</h1><p>We changed the corrective demonstrations and trained each motor twice. Each run used the same base actor, model size, loss and number of updates. The second run changed both the starting weights of the recovery motor and the draws of training examples. Both runs faced the same 54 scenes across nine LIBERO instructions.</p>
    <p><a href="../coverage/index.html">Watch the 216 seed-11 trajectories</a> · <a href="../coverage_seed22/index.html">Watch the 216 seed-22 trajectories</a></p>
    <h2>Full tasks completed at the same recovery opportunity</h2><p>Ordinary ACT continues acting. Each recovery motor enters at the same late opportunity, if available, and then acts from fresh observations at the ordinary cadence. The two 91-example fits have equal numbers of teaching trajectories. Fourteen examples change between sets.</p>"""
    page += table(["Training seed", "Test group", "Starts", "Ordinary ACT", *MOTORS.values()], cadence_rows)
    page += "<h2>Full tasks completed when retry is optional</h2><p>All three selectors were fitted using the original recovery motor. Each chooses between continuing ordinary ACT and retrying at a single late opportunity. Each result uses the selected physical rollout from the matched pair. Gains and losses count cases against ordinary ACT.</p>"
    page += table(["Training seed", "Teaching", "Signed geometric turn", "Direct gate", "By instruction"], policy_rows)
    page += f"<p>The complete causal gate inputs agreed across training seeds on {audited['equal_features']}/54 ordinary rollouts. Independently evaluating the original selectors on the second rollout histories reproduced all three choices together on {audited['equal_choices']}/54. These are repeated training runs over the same starts. Generalization across new tasks remains a separate question.</p>"
    teacher = root / "coverage_teacher/summary.json"
    if teacher.exists():
        diagnostic = read(teacher)["panels"]
        labels = {"all":"All instructions","familiar":"Four originally taught",
                  "newly_taught":"Two newly taught","withheld":"Three withheld"}
        panel = [[labels[k], p["n"], p["ordinary"], p["early"], p["late"]] for k, p in diagnostic.items()]
        page += "<h2>Which failures could the reference controller recover?</h2><p>After opening the first seed, we gave the controller the successful reference trajectory and its grasp phase. It was evaluated on the same scenes and ordinary-policy prefixes.</p>"
        page += table(["Test group", "Starts", "Ordinary ACT", "Reference early", "Reference late"], panel)
        page += '<p><a href="../coverage-teacher/index.html">Watch both reference controllers and their learned student</a></p>'
    page += '<p><a href="results.json">Download the paired scores, decisions and equality checks</a></p></html>'
    (out / "index.html").write_text(page + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
