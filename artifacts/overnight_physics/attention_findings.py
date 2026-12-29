"""Summarize the registered memory interventions using verified native task outcomes."""
import json


def integrate_attention(root, sections, parts):
    from recovery_findings import integrate_recovery
    integrate_recovery(root,sections,parts)
    def read(path):
        return json.loads((root / path).read_text())

    if (root/"token_maturity/seed_sensitivity.json").is_file():
        parts.append(dict(name="History revision · robustness across tasks and training seeds",color="positive",text="Each of three fitted motors gained native goals when older frames could read later observed evidence. Ten of the sixteen task identities gained and six tied. Leaving any one task out preserved at least a 23.3-point gain.",href="../token_maturity/seed_sensitivity.json"))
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
            rows=rows, note="On reset all twelve input slots hold the same observation. At tick 20 the buffer contains twelve distinct observation times. In the last condition both robots use the ordinary policy during the first twenty actions. Afterward, one readout permits each older slot to use the whole observed window. The other recomputes it with a mask over later slots of that same window. At every query the newest mixed token is identical for the two readout rules on a common history."))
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


    audit = root/"turn_transfer/reader/audit.json"
    if audit.exists():
        a = read("turn_transfer/reader/audit.json")
        rows = []
        for actor, label in (("causal","Causal ACT"),("bidi","Observed-window ACT")):
            g = a["groups"][actor+"/held_out_instruction"]
            for group, desc in (("registered","Earlier phase, same tape"),("registered_on_same_supported_positives","Earlier phase, same positive subset"),("same_query_tick","Same tick, other layout")):
                p = g[group]
                rows.append([label,desc,p["pairs"],p["tasks"],*[f"{100*p['rates'][k]['rate']:.1f}%" for k in ("visual_turn","mixed_turn","mixed_velocity","kinematics")]])
        sections.append(dict(title="Does the direction of a turn identify an acquisition on another task?",
            head=["Source motor","Control used for comparison","Event pairs","Task identities","Raw visual turn","Mixed turn","Mixed velocity","Measured hand and jaw"],
            rows=rows,note="Freeze every weight. For each test instruction, fit a mean event-minus-control direction using other task identities. Use the signed, full-dimensional change of unit tangent at consecutive plan requests. The same-tape control is always earlier. The same-tick secondary control is a separate run on the same instruction where the target has yet to lift. It keeps the positive event and trained direction fixed. All rates weight each represented instruction equally."))
        parts.append(dict(name="Signed turns · watch held lifts under two control comparisons",color="mixed",
            text="Watch actual camera windows and measured grip. Earlier windows are easy to distinguish from a lift. At the exact same task time, learned turns scored 58.3% for both ACTs on the supported pairs. The reader shows the timing of every feature and image and the residual difference in hand motion.",
            href="../turn_transfer/reader/index.html"))

    for path,title,desc in (
        ("encoder_ablation/sensor_readout/third/reader/index.html","Rotate a trained full-space turn at the moment of the decision","Scrub both real cameras for all 45 sensor histories. The three axes are for display. Every signed timing score is computed in all 4,610 coordinates with the fixed calibration direction."),
        ("physical_time/reader/index.html","Watch all three physical-time timing policies","Start with the same camera scene and scrub the native motor runs. Follow the links to the fresh-layout gallery, direct-gate comparison, or full-dimensional timing geometry."),
        ("joint/joint_chart/report/index.html","Can a jointly trained invertible camera make geometry useful?","Inspect native outcomes and complete motor trajectories when a reversible 2,304-coordinate camera map trains together with the motor and boundary rule."),
        ("encoder_ablation/path_area/report/index.html","See the oriented motion inside a chunk","Inspect the observed camera frames and nine genuine emitted states. The full readout uses every one of 18,336 coordinate-plane areas."),
        ("token_maturity/reader/index.html","Watch real history change the next action","Scrub all 96 pairs. Inspect the twelve actual token differences, the identical newest token and the seven motor coordinates in the first differing plan."),
        ("encoder_ablation/recovery_credit/reader/index.html","Watch a physical regrasp and inspect every gate coordinate","Choose one of 180 test conditions and watch both measured physical futures. Compare terminal goals, sensed finger aperture, and all 192 contributions to the recovery utility."),
        ("joint/plan_context/report/index.html","See the planned motion and its observed deviation","Scrub actual robot films, compare the signed geometric policy with its own timing controls, and inspect when their actions and goals diverge."),
        (recall+"/report/index.html","See which older observations received attention","Watch the native runs and inspect the three slots selected by the action decoder and a matched source demonstration."),
        ("dualview/ordered/native_view/index.html","Watch the temporal camera with and without wrist access","Compare all exterior and wrist movies across 240 matched starts and motor seeds, including the wrist image recorded but hidden from the control motor."),
        ("dualview/static/native_view/index.html","Watch the spatial camera with and without wrist access","Scrub both sensor views on the independent spatial and semantic encoder across every recorded pair.")):
        if (root/path).is_file():
            parts.append(dict(name=title,text=desc,href="../"+path))

    if (root/"encoder_ablation/recovery_credit/verified.json").is_file():
        d = read("encoder_ablation/recovery_credit/scores.json")
        rows=[]
        for scope in ("all","familiar","heldout"):
            for model in ("turn/adapted","direct/adapted","turn/frozen","direct/frozen"):
                a=d["rates"][scope][model+"/positive"]
                rows.append([scope,model.replace("/"," · "),f"{a['goals']}/{a['n']}",a["calls"],a["gains"],a["losses"],f"{a['blind_matched_expected']:.2f}"])
        sections.append(dict(title="Can actual carry-versus-retry rewards train the temporal mixer?",
            head=["Gate training exposure","Readout · mixer training","Native task goals","Retries","Rescued vs carrying","Spoiled vs carrying","Blind same-budget expected goals"],rows=rows,
            note=f"Twelve new fits use 60 calibrated pairs. The motor observes only a genuine 20-tick exterior-camera, gripper, action and instruction history. Every test choice selects one of two previously executed physical futures from the same state. The test has 180 conditions in nine instructions. {d['calibration_decisive']} calibration pairs and {d['informative_test_conditions']} test pairs had different terminal outcomes. All controllers share a predetermined lift opportunity and the same reference-conditioned retry primitive. The score file includes source-median thresholds, held-out tasks and uncertainty."))
        a,b=[d["rates"]["all"][k+"/adapted/positive"] for k in ("turn","direct")]
        parts.append(dict(name="Outcome learning · train the mixer from the value of a regrasp",color="mixed",
            text=f"Geometry recovered {a['goals']}/180 whole tasks with {a['calls']} retries. An equally trained direct readout recovered {b['goals']}/180 with {b['calls']} retries. Both use the original action-trained motor mixer. These are measured branch outcomes scored retrospectively.",href="../encoder_ablation/recovery_credit/scores.json"))
