"""Summarize the registered memory interventions using verified native task outcomes."""
import json


def integrate_attention(root, sections, parts):
    def read(path):
        return json.loads((root / path).read_text())

    recall = "encoder_ablation/token_recall"
    if (root / recall / "verified.json").is_file():
        record = read(recall + "/scores.json")
        rows = []
        for key, label in (("all", "All instructions"), ("familiar", "Familiar instructions"), ("excluded", "Withheld long instructions")):
            full = record["paired"]["full_vs_prefix"][key]
            top = record["paired"]["attention_vs_donor"][key]
            n = full["seeded_executions"]
            counts = full["successes"] | top["successes"]
            rows.append([label, n, *[counts[k] for k in ("full", "prefix", "attention", "donor")],
                         " to ".join(f"{100*v:+.1f}" for v in top["task_interval"]) + " pp"])
        sections.append(dict(title="Does the current scene tell attention which past frames to reinterpret?",
            head=["Task exposure", "Starts × motor seeds", "Revise all", "Freeze past", "Revise top three", "Three donor slots", "Top three minus donor, task interval"], rows=rows,
            note="At each ten-tick plan request the same frozen motor reads the same newest token. The top-three condition selects previous slots using its ordinary action decoder’s attention to the original, fully revised history. The control selects three slots from an unrelated source demonstration at the corresponding control tick. Each condition was driven to the simulator’s native goal or timeout. The demonstration and deployment cameras operated at different rates."))
        r = record["paired"]["attention_vs_donor"]["all"]
        parts.append(dict(name="Temporal mixer · let the decoder choose three earlier slots", color="mixed",
            text=f"Across {r['seeded_executions']} executions per condition the decoder’s own top-three selection solved {r['successes']['attention']} and source-demonstration selection solved {r['successes']['donor']}. This directly tests the value of using attention to choose which historical tokens to revise.",
            href="../"+recall+"/scores.json"))

    if (root / recall / "yoked/results.json").is_file():
        y = read(recall + "/yoked/results.json")
        g = y["groups"]["all"]["goal"]
        parts.append(dict(name="Temporal mixer · replay attention slots from the same task", color="mixed",
            text=f"One policy picked three slots from its own scene. The other used slots from a separate live run of the same instruction at the same rate and motor seed. Native goals were {g['attention']} and {g['yoked']} of {g['n']}, with {g['wins']} gains and {g['losses']} losses. The selected slots differed on {y['different_mask_queries']} of {y['common_queries']} queries before the applied actions diverged.",
            href="../"+recall+"/yoked/results.json"))

    if (root / "token_maturity/verified.json").is_file():
        m = read("token_maturity/scores.json")
        rows = []
        for cohort, label in (("original", "Original instructions and layouts"), ("replication", "Separate instructions and layouts"), ("all", "Both panels")):
            g = m["groups"][cohort+"/all"]
            c = g["contrasts"]["full/mature_prefix"]["goal"]
            rows.append([label, g["n"], *[g["rates"][a] for a in ("full","prefix","reset_prefix","startup_prefix","mature_prefix")],
                         " to ".join(f"{100*v:+.1f}" for v in c["task_interval"])+" pp"])
        sections.append(dict(title="Does revising genuine history help when the initial controls are identical?",
            head=["Instructions and starts", "Trials per rule", "Always revise", "Always freeze past", "Freeze only on reset", "Freeze at ticks 0 and 10", "Freeze only from tick 20", "Always revise minus freeze from 20, task interval"],
            rows=rows, note="On reset all twelve input slots hold the same observation. At tick 20 the buffer contains twelve distinct observation times. In the last condition both robots use the ordinary policy during the first twenty actions. Only permission to revise already-observed historical slots changes afterward. At every query the newest mixed token is identical for the two readout rules on a common history."))
        x = m["groups"]["all/all"]["contrasts"]["full/mature_prefix"]["goal"]
        parts.append(dict(name="Temporal mixer · isolate genuine history after reset", color="positive" if x["task_interval"][0] > 0 else "mixed",
            text=f"Keeping the first twenty actions identical, allowing later history revision solved {x['a']}/{x['n']}. Freezing the older slots afterward solved {x['b']}/{x['n']}. This comparison isolates the later sensory history from the different commands that repeated startup slots can cause.",
            href="../token_maturity/scores.json"))
        p = read("token_maturity/reset_positions.json")["summary"]
        a,b = p["fp32/trained"],p["fp32/zero"]
        parts.append(dict(name="Temporal mixer · test the source of the startup difference", color="mixed",
            text=f"At {a['decisions']} physical resets each input repeats twelve times. The largest change in an initial arm command between the two history rules was {a['largest_reset_command_change']:.5g} with trained slot positions and {b['largest_reset_command_change']:.5g} with those positions set to zero, at full precision. This diagnostic recomputes proposals on the very same images.",
            href="../token_maturity/reset_positions.json"))

    if (root / "joint/joint_chart/verified.json").is_file():
        c = read("joint/joint_chart/summary.json")
        modes = ("original_turn", "charted_turn", "original_direct", "charted_direct", "original_duration_draw", "charted_duration_draw")
        rows = []
        for scope, label in (("all","All instructions"),("familiar","Motor trained on instruction"),("excluded","Motor held out instruction")):
            rows.append([label, *[f"{c['outcomes'][k][scope]['success']}/{c['outcomes'][k][scope]['n']}" for k in modes]])
        sections.append(dict(title="Does learning the full visual geometry together with the action policy help?",
            note="Six new fits start from the matched strong ACT motors. An identity-initialized invertible mapping transforms all 2,304 visual coordinates before temporal mixing, action prediction and timing. Motor and coordinates learn together on the ordered action path. The underlying visual backbone stays frozen. Each motor runs on the same 40 physical starts, repeated across three fit seeds. Random duration draws use the corresponding geometric motor.",
            head=["Exposure","Geometry","Geometry + learned chart","Direct","Direct + learned chart","Random clock","Random + learned chart"], rows=rows))
        z = c["paired"]["charted_turn vs original_turn"]["all"]
        parts.append(dict(name="Joint training · a learnable invertible visual coordinate system", color="positive" if z["interval"][0] > 0 else "mixed",
            text=f"Learning the visual coordinates and geometric motor jointly solved {z['a']}/{z['n']} complete tasks. Learning the geometric motor in the original coordinates solved {z['b']}/{z['n']}. The paired comparison includes {z['wins']} gains and {z['losses']} losses across the same initial scenes.",
            href="../joint/joint_chart/summary.json"))

