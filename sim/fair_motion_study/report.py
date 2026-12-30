"""Write a short lab notebook from currently paired native files. Partial panels retain their n."""
from datetime import datetime,timezone
import json
from pathlib import Path

import learning_curve


def markdown(root):
    overview=root/"overview"
    def read(path):
        p=root/path
        return json.loads(p.read_text()) if p.is_file() else {}
    pairs=read("overview/paired_summary.json")
    out=["# Action tokenisation in the LIBERO simulator","",
         "The robot encodes exterior and wrist images with gripper state, past commands and the instruction. A causal mixer uses that history to update an embedding trajectory. A geometric clock can request a new ordered action sequence when the trajectory turns. A direct gate learns the same request from the current contextual state. A fixed policy requests it after a set number of controls.","",
         "A goal is an official LIBERO terminal success. A start is one instruction, initialization and training seed or sampler draw. At 20 Hz, a fixed 10-tick interval is half a second. Each panel uses paired starts. The same-motor donor runs the recipient's own action decoder at intervals chosen on the other layout of the same task.","",
         "Updated "+datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")+". The goal columns count individual episodes. The difference column gives each instruction equal weight, averaging its paired starts first. Intervals resample instructions. Incomplete panels show their actual matched count.",""]
    if (root/"tape_replication/verified.json").is_file():
        out.extend(["## Findings at a glance", "",
                    "| Evidence | What the robot actually did |", "|---|---|",
                    "| 🟢 Learned interval order | The original signed motor reached 110/240 goals at its own boundaries and 92/240 after rotating its own interval sequence. Both spent about 7.3 planning calls per 100 controls. |",
                    "| 🟡 Equal planning budgets | With thresholds fixed from separate source scenes, geometry and fixed ten tied at 44/60 familiar starts and tied again at 49/60 on fresh layouts. |",
                    "| 🔴 Transfer of disturbance-specific timing | The discovery gain over opposite-displacement timing (34/72 versus 29/72) became 26/72 versus 26/72 on fresh layouts and 15/72 versus 18/72 on additional instructions. |",
                    "| 🟢 Predicting action consequences | On 240 matched starts the anticipating geometric policy solved 69 goals, versus 55 with sensory prediction loss removed and 50 with actions hidden from the sensory predictor. |",
                    "| 🔴 Upstream architecture comparison | At 38,400 updates, stock reached 51/240 goals, history with fixed timing 14/240, and geometry 12/240. Feeding back the geometric policy’s own commands more than doubled its expert-trajectory arm error. |", ""])
        repaired=read("feedback_repair/verified.json").get("arms",{})
        if repaired:
            out.extend([f'The fresh physical test of measured motion instead of issued commands reached **{repaired["motion_turn_live"]["goals"]}/120** with geometric timing, versus **{repaired["command_turn_live"]["goals"]}/120** with issued-command history and **{repaired["stock_matched_live"]["goals"]}/120** for stock with the matched action loss. The complete ten-arm table appears below.', ""])
    optical=read("contact/optical_summary.json")
    demonstration=read("demonstrations/summary.json")
    if optical:
        exterior=optical["results"]["newtask"]["Exterior patches"]
        a,b=exterior["released_v1c"],exterior["released_dino"]
        out.extend(["## Does the camera retain real motion?","",
                    f"After four real robot commands, the exterior patch features moved farther than a one-pixel diagonal shift of a stationary image on {a['higher']}/{a['n']} tapes with INERTIA and {b['higher']}/{b['n']} with DINO. The set covers four held-out instructions. The wrist camera was already near ceiling. INERTIA’s exterior features occupied fewer effective dimensions, so this result establishes a particular form of motion sensitivity.",
                    "","[See the actual images and both embedding responses](../reader/optical.pdf) · [Per-instruction counts and rank](../contact/optical_summary.json)",""])
    strongest=demonstration.get("placement_interaction",{}).get("9600_unseen")
    if strongest:
        out.extend(["## Can the mixer learn where a fixed cutter should split?","",
                    "The boundary is a fixed angle rule in the full 96-dimensional mixed space. In one training arm the action loss can change that space through the boundary decision. In the other, we stop that gradient. On the same forty held-out demonstrations we compare each motor’s own cuts with eight deterministic permutations of its exact intervals. Each permutation preserves the number of launches and the final partial chunk.","",
                    "| Training path | Expert arm error at learned cuts | Error after reordering identical intervals |","|---|---:|---:|"])
        for name,label in (("magnitude","Gradient through the cut"),("magnitude_stop","Cut gradient stopped")):
            arm=demonstration["arms"][name+"_9600_unseen"]["task_weighted"]
            out.append(f'| {label} | {arm["own_arm"]:.5f} | {arm["same_gaps_arm"]:.5f} |')
        lo,hi=strongest["task_interval"]
        out.extend(["",f'Allowing the gradient improved this placement effect on {strongest["lower_instructions"]}/10 held-out instructions. The mean difference was {strongest["effect"]:.5f} in arm error (task-bootstrap 95% interval {lo:.5f} to {hi:.5f}). All three training seeds are included. The robot receives recorded expert observations in this test. The autonomous same-motor comparison appears below.',
                    "","[See the precise 96-dimensional bend at every cut](../reader/bend/episode_58.pdf) · [Per-task replay results](../demonstrations/summary.json)",""])
    literal_cross = read("demonstrations/literal_cross/summary.json")
    if literal_cross:
        test = literal_cross["splits"]["unseen"]
        fixed = test["recipients"]["fixed"]
        out.extend(["### Do those cuts carry useful information to a different action decoder?", "",
                    f'We froze an independently trained fixed-timing decoder and gave it the cut schedules from the two ordinary-angle models. On each of {test["episodes"]} held demonstrations we also tested 64 permutations of the exact intervals from each schedule. All methods saw the same recorded observations.', "",
                    "| Schedule sent to the independent decoder | True cut order, arm error | Shuffled order, arm error |", "|---|---:|---:|"])
        for mode,label in (("magnitude","Downstream action credit"),("magnitude_stop","Cut gradient stopped")):
            r = fixed["clocks"][mode]["metrics"]["arm"]
            out.append(f'| {label} | {r["own"]:.5f} | {r["permutation"]:.5f} |')
        eff = fixed["credited_minus_stopped_placement"]["arm"]
        out.extend(["",f'The placement effect improved on {sum(v<0 for v in eff["by_task"])}/{len(eff["by_task"])} held instructions. The interaction was {eff["estimate"]:.5f} (95% task interval {eff["task_interval"][0]:.5f} to {eff["task_interval"][1]:.5f}). This is a retrospective action-imitation test with prerecorded timing. Autonomous scores follow.', "",
                    "[All recipient motors and placements](../demonstrations/literal_cross/summary.json)", ""])
    def section(title,description,rows):
        out.extend(["## "+title,"",description,"","| Physical comparison | Starts | Goals A / B | Only A / only B | Decoder calls per 100 controls A / B | Difference in percentage points [task bootstrap 95%] |","|---|---:|---:|---:|---:|---:|"])
        written=0
        for label,group,cohort in rows:
            t=pairs.get(group,{}).get(cohort)
            if t is None or not t["n"]:continue
            a,b=t["goals"];g,l=t["only"];pa,pb=t["paid"];sa,sb=t["pooled_steps"];low,high=t["paired_task_interval_pp"]
            out.append(f'| {label} | {t["n"]} | {a} / {b} | {g} / {l} | {100*pa/sa:.2f} / {100*pb/sb:.2f} | {t["task_mean_pp"]:+.2f} [{low:+.2f}, {high:+.2f}] |')
            written+=1
        if not written:out.append("| Awaiting completed pairs | — | — | — | — | — |")
        out.append("")
    section("What changes when the robot receives the same planning budget?",
            "The original thresholds were chosen on demonstration trajectories. The second calibration changed only a scalar threshold on six separate native source scenes and checked it on six additional scenes before deployment. The genuine held-out long suite changes instruction distribution and task horizon simultaneously.",
            [("Original geometry / fixed 10","INERTIA 9600 / turn vs fixed_#_live","nominal"),
             ("Recalibrated geometry / fixed 10, familiar tasks","native-calibrated INERTIA / turn vs fixed10","familiar"),
             ("Recalibrated geometry / direct, familiar tasks","native-calibrated INERTIA / turn vs direct","familiar"),
             ("Recalibrated geometry / fixed 10, long suite","native-calibrated INERTIA / turn vs fixed10","withheld_in_miniature"),
             ("Same geometric motor, new / original threshold","native-calibrated INERTIA / turn vs original_threshold","nominal"),
             ("Recalibrated geometry / borrowed timing","native-calibrated INERTIA / turn vs same_motor_donor","nominal"),
             ("Layouts 9 and 39, recalibrated geometry / borrowed","Independent calibrated INERTIA / turn vs turn_11_donor","nominal"),
             ("Layouts 9 and 39, recalibrated geometry / fixed 10","Independent calibrated INERTIA / turn vs fixed_11_live","nominal"),
             ("Layouts 13 and 47, full-width geometry / borrowed","Reserved full-width INERTIA / turn vs turn_11_donor","nominal")])
    progress=read("native/native_goal_progress.json").get("cohorts",{}).get("final/9600",{}).get("policies",{})
    if "turn" in progress:
        long=progress["turn"]["withheld_long"]
        out.extend(["### Where do the long instructions fail?", "",
                    f'Across {long["n"]} starts on the ten withheld instructions, the signed controller touched the requested object on {long["touched_target"]}, lifted it on {long["lifted_target"]}, and newly fulfilled a goal predicate on {long["new_clause_ever"]}. The failure often occurs before grasp acquisition. The corresponding fixed controller touched {progress["fixed"]["withheld_long"]["touched_target"]} and lifted {progress["fixed"]["withheld_long"]["lifted_target"]}. All these physical measurements are used only for evaluation.', "",
                    "[Per-control contact and native task predicates](../native/native_goal_progress.json)", ""])
    section("Does the particular timing help?",
            "Here the signed motor stays fixed while its live decisions, a periodic schedule or a recorded schedule control when it is called. Displacement tests move a named object by 30 mm before observation 23. Other-layout schedules can diverge before the displacement. If the donor finishes first, its recorded gap sequence repeats. The linked coverage audit truncates both arms to the observed donor support.",
            [(label,"INERTIA 9600 / turn vs "+tag,part) for label,tag,part in [
                ("Geometry / borrowed timing, nominal","turn_#_donor","nominal"),("Geometry / own interval sequence rotated, nominal","turn_#_rotated","nominal"),("Geometry / same motor at fixed 10, nominal","turn_#_at10","nominal"),("Geometry / borrowed timing, displaced","turn_#_donor","shift"),
                ("Geometry / same motor at 10, displaced","turn_#_at10","shift"),("Geometry / direct, displaced","direct_#_live","shift")]]+
            [("Full 12-layer INERTIA / fixed","intact 2400 / turn vs fixed_11_live","nominal"),
             ("Full 12-layer INERTIA / direct","intact 2400 / turn vs direct_11_live","nominal"),
             ("Literal bend with / without timing gradients","literal 9600 / magnitude vs magnitude_stop_11_live","nominal")])
    section("Head-to-head in the upstream π0.5 miniature",
            "All five arms start from identical weights and see identical sampled controls. The motor uses upstream SigLIP and the π0.5 Gemma/AdaRMSNorm action expert. Stock uses the current observation and standard flow objective. Stock-matched receives the extra ordered-action loss. Mixed-fixed adds the same causal history token used by the adaptive clocks. The supplemental fourfold budget starts at each arm’s exact 9,600-update weights, with a common optimizer restart and an unchanged sample sequence.",
            [(str(step)+" updates, "+label,f"upstream mini {step} / {a} vs {b}","nominal") for step in (2400,9600,19200,38400) for label,a,b in [
                ("geometry / stock","turn_live","stock_live"),("mixed-fixed / stock-matched","mixed_fixed_live","stock_matched_live"),
                ("geometry / mixed-fixed","turn_live","mixed_fixed_live"),("geometry / direct","turn_live","direct_live"),
                ("geometry / borrowed timing","turn_live","turn_donor")]])
    mini = root / "pi_mini"
    if (mini / "extended_fit.complete").is_file():
        learning_curve.write(mini)
        curves = read("pi_mini/learning_curve.json")["panels"]
        if (mini / "learning_curve.pdf").is_file():
            out.extend(["### What did four times the training buy?", "",
                        "Every row below requires all five arms at both training budgets on the very same physical starts. The full figure also follows a balanced seed across five checkpoints and shows error on source demonstrations separately.", "",
                        "| Model | Paired starts | Goals at 9,600 updates | Goals at 38,400 updates |", "|---|---:|---:|---:|"])
            curve = curves["full"]
            for mode, label in zip(learning_curve.MODES, learning_curve.LABELS):
                out.append(f'| {label} | {curve["n"]}/{curve["expected"]} | {curve["rows"]["9600"][mode]["goals"]} | {curve["rows"]["38400"][mode]["goals"]} |')
            out.extend(["", "[Training curves on matched scenes](../pi_mini/learning_curve.pdf) · [Every checkpoint and enrolled start](../pi_mini/learning_curve.json) · [Upstream sampler parity](../pi_mini/parity.json) · [Loss and gradient parity](../pi_mini/loss_parity.json)", ""])
    feedback=read("pi_mini/feedback_results.json")
    if feedback:
        out.extend(["## What failed when the policy had to act for itself?", "",
                    "We replayed one held demonstration from each of 28 source instructions. The cameras, measured robot state, instruction, fixed eight-control cadence and sampler noise stayed identical. On one pass the history contained the demonstrator’s previous commands. On the other, it contained the motor’s own previously issued commands. Every policy still received the recorded physical observations.", "",
                    "| Policy at 38,400 updates | Expert command history, arm error | Own command history, arm error |", "|---|---:|---:|"])
        for mode,label in zip(learning_curve.MODES,learning_curve.LABELS):
            expert,own=feedback["summary"][mode]["all"]["arm_mae"]
            out.append(f"| {label} | {expert:.4f} | {own:.4f} |")
        out.extend(["", "Stock ignores previous commands and provides an exact input-invariance check. The replay identifies sensitivity to self-generated commands. A separate closed-loop test below asks whether changing the input helps the robot reach the goal.", "", "[All 420 episode × seed × policy records](../pi_mini/feedback_results.json)", ""])
    if (root/"feedback_repair/measured_feedback.json").exists():
        section("Can measured physical motion replace the shortcut?",
                "From each arm’s 38,400-update checkpoint, both treatments receive another 4,800 identical batches. The new mixer sees the observed translation, change in orientation and change in finger aperture over the preceding control. The original mixer sees the command that was sent. Both see the two cameras, measured pose and fingers, instruction and outstanding action queue. We froze the entire 40-instruction layout-27 panel before deployment.",
                [(label,"Measured feedback / "+a+" vs "+b,"nominal") for label,a,b in (
                    ("Geometric, measured / issued history","motion_turn_live","command_turn_live"),
                    ("Direct, measured / issued history","motion_direct_live","command_direct_live"),
                    ("Fixed, measured / issued history","motion_fixed_live","command_fixed_live"),
                    ("Measured geometry / stock","motion_turn_live","stock_live"),
                    ("Measured geometry / stock with matched action loss","motion_turn_live","stock_matched_live"),
                    ("Measured geometry / measured fixed","motion_turn_live","motion_fixed_live"),
                    ("Measured geometry / measured direct","motion_turn_live","motion_direct_live"),
                    ("Measured geometry / own motor at fixed 8","motion_turn_live","motion_turn_at8"))])
    section("What happens on the released π0.5 motor?",
            "The released checkpoint stays fixed in every row. The new observers read the released spatial features, task, robot state and held plan. The first two fixed schedules share randomness at common physical launch times. The same starting scenes make this a practical benchmark; the released motor and our miniature have different pretraining histories.",
            [("Every 8 / every 10, nominal","pi05 / fixed8 vs fixed10","nominal"),("Every 8 / every 10, displaced","pi05 / fixed8 vs fixed10","shift"),
             ("Outcome-trained geometry / fixed 8","pi05 + timing / turn vs fixed","nominal"),
             ("Outcome-trained geometry / direct","pi05 + timing / turn vs direct","nominal"),
             ("Outcome-trained geometry / borrowed","pi05 + timing / turn vs donor","nominal"),
             ("True 600-step / masked binary training, geometry","released binary reward / turn","nominal"),
             ("True 600-step / masked binary training, direct","released binary reward / direct","nominal")])
    section("What does anticipation or a better action supervisor change?",
            "The independent from-scratch flow family predicts 20 ordered actions. The anticipation variant also predicts future two-view image regions and measured end-effector and gripper state from the ordered plan. The correction study labels the physical states visited by miniature and released motors. Each family has its own matched fixed and direct controls.",
            [(label,group,"nominal") for label,group in [
                ("Small flow geometry / fixed","flow 9600 / turn vs fixed_live"),
                ("Small flow geometry / direct","flow 9600 / turn vs direct_live"),
                ("Small flow geometry / borrowed","flow 9600 / turn vs turn_donor"),
                ("Sensory prediction geometry / fixed","anticipation 9600 / turn vs fixed_live"),
                ("Sensory prediction geometry / direct","anticipation 9600 / turn vs direct_live"),
                ("Consistent / redrawn overlapping noise, geometry","consistent vs redrawn noise / turn_live"),
                ("Consistent / redrawn overlapping noise, fixed","consistent vs redrawn noise / fixed_live"),
                ("Correction / continuation-only, geometry","visited vs demonstration labels / turn_live"),
                ("Correction / continuation-only, fixed","visited vs demonstration labels / fixed_live")]])
    section("Which part of sensory prediction helps?",
            "The full model predicts future wrist and exterior observations and robot state from an ordered plan. The comparison to plain flow also changes which phases of demonstrations are sampled. The two dedicated controls keep the architecture and phase sampling identical. One removes the future-sensor training loss. The other hides only the action inputs to the sensory predictor, while the motor and the clock still receive their normal inputs. These follow-up controls were registered after the initial flow results.",
            [(mode+" timing · full / "+label,"Anticipation "+mode+" vs "+target,"nominal")
             for mode in ("turn","direct","fixed") for target,label in (("flow","plain flow"),
                ("anticipation_controls/no_sensor_loss","zero sensor-loss weight"),("anticipation_controls/no_action_input","action-blind sensory predictor"))])
    latency = read("anticipation/latency.json")
    if latency:
        out.extend(["## Does requesting fewer plans make the controller faster?", "",
                    "We timed four recorded validation episodes at batch one on an RTX 4090. A fixed clock can buffer raw frames and read them only at a known boundary. Adaptive clocks inspect observations between boundaries. Times include camera encoding, mixing and motor sampling. They exclude physics, image capture, resizing and network transfer.", "",
                    "| Anticipating policy | Milliseconds per control |", "|---|---:|"])
        for label, mode, rule in (("Fixed, read at boundaries","fixed","lazy_fixed"), ("Fixed, read every tick","fixed","dense"), ("Direct, read every tick","direct","dense"), ("Geometric, read every tick","turn","dense")):
            runs = latency[mode][rule]
            ms = sum(r["wall_ms"]*r["ticks"] for r in runs) / sum(r["ticks"] for r in runs)
            out.append(f'| {label} | {ms:.2f} |')
        out.extend(["", f'The two fixed implementations differed by at most {latency["fixed"]["implementation_error"]["maximum"]:.5f} in commanded action across these four tapes.', "", "[Per-tape and per-component timings](../anticipation/latency.json)", ""])
    section("Did timing respond to the actual object movement?",
            "The anticipating policy predicts how its camera and robot observations will evolve during an action chunk. After a 30 mm displacement, we compare its live clock with its own schedule from another layout, and with schedules from this exact layout when the object stayed put or moved the other way. Clean and opposite tapes return to live decisions once their observed recording ends. These same-layout controls were added after inspecting the earlier six-instruction disturbance comparison.",
            [("Geometric / other layout", "anticipation 9600 / turn vs turn_donor", "shift"),
             ("Geometric / same motor at fixed 10", "anticipation 9600 / turn vs turn_at10", "shift"),
             ("Geometric / direct gate", "anticipation 9600 / turn vs direct_live", "shift")]+
            [(mode+" / "+arm+" scene", f"Anticipation displacement / {mode} vs {arm} tape", "shift")
             for mode in ("turn", "direct") for arm in ("clean", "opposite")])
    out.extend(["[Watch the robot use its live clock and its opposite-displacement clock on the same scene](index.html?study=Opposite%20displacement%20%C2%B7%20original%20six%20instructions)", ""])
    if (overview/"displacement-discovery.png").is_file():
        out.extend(["![Exterior and wrist cameras, launch times and terminal state under live and opposite-displacement timing](displacement-discovery.png)", "",
                    "One of the five live-only wins, selected by the first training seed and case identifier. Both policies see the actual displaced scene and generate their own actions. The replay arm changes when it asks for those actions. The two horizontal rows show every paid request.", "",
                    "[Full-resolution figure](displacement-discovery.pdf) · [Case selection and exact control ticks](displacement_figures.json)", ""])
    if (root/"tape_replication/tape_replication.json").is_file():
        section("Does the disturbance result repeat on new scenes?",
                "The original live geometric clock solved five more of 72 displaced scenes than the same motor following timing from the opposite displacement. We froze all nine model weights, instructions, layouts and comparisons before entering layouts 2 and 45. Six instructions repeat the original displacement test and six are additional instructions from the same training suites. Each row enrolls 72 starts across three training seeds.",
                [(label+" · "+condition, f"Prospective disturbance {group} / {a} vs {b}", "shift")
                 for group, label in (("replication","Original instructions"),("additional_instructions","Additional instructions"))
                 for condition,a,b in (("geometry / own opposite timing","turn_live","turn_opposite"),
                                       ("direct / own opposite timing","direct_live","direct_opposite"),
                                       ("geometry / own clean timing","turn_live","turn_clean"),
                                       ("geometry / same motor fixed 10","turn_live","turn_at10"),
                                       ("geometry / direct","turn_live","direct_live"))])
        out.extend(["[Frozen registration](../tape_replication/tape_replication.json) · [Discovery timing and cue verification](../disturbance_tapes/verified.json)", ""])
    repeat = read("tape_replication/verified.json").get("groups", {})
    if repeat:
        original, additional = [repeat[g]["turn/opposite"] for g in ("replication", "additional_instructions")]
        out.extend([f'The five-goal discovery advantage failed its prospective replication. On the original instructions with new layouts, live timing rescued {original["only_live"]} runs and lost {original["only_replay"]}. On the additional instructions it rescued {additional["only_live"]} and lost {additional["only_replay"]}. These comparisons test whether this scene’s exact clock adds value to the same robot, with the same motor, reacting to the actual images at each request.', "",
                    "[Verified outcomes and prefix integrity for the complete replication](../tape_replication/verified.json) · [View the new-layout rollouts](index.html?study=Opposite%20displacement%20%C2%B7%20Fresh%20layouts)", ""])
        images = [("displacement-replication-gain", "A live-only win on a new layout"),
                  ("displacement-replication-loss", "A borrowed-timing-only win on a new layout")]
        for name,label in images:
            if (overview/(name+".pdf")).is_file():
                out.extend([f'[{label}]({name}.pdf)', ""])
    handoff=read("correction/handoff_audit.json")
    if handoff:
        base=handoff["raw"]
        out.extend(["## Can a stronger controller recover the miniature’s own states?","",
                    "On thirty source-validation scenes we switched controllers after 64 commands (3.2 seconds). Each handoff inherits the robot and objects exactly where the first controller left them. Each controller then uses its own normal timing.","",
                    "| First 64 controls | Remaining controls | Completed tasks |","|---|---|---:|"])
        for tag,first,last in (("mini","Small flow policy","Small flow policy"),("mini_teacher","Small flow policy","Released π0.5"),
                               ("teacher_mini","Released π0.5","Small flow policy"),("teacher","Released π0.5","Released π0.5")):
            entry=base["validation/"+tag];out.append(f'| {first} | {last} | {entry["goals"]}/{entry["n"]} |')
        forward=handoff["groups"]["validation/mini_teacher"];back=handoff["groups"]["validation/teacher_mini"]
        out.extend(["",f'Among the {forward["exact_inputs"]} miniature starts with identical pre-handoff images, robot states and commands, handing off to the released controller rescued {forward["gained"]} and cost {forward["lost"]}. Handing off in the opposite direction cost {back["lost"]} and rescued {back["gained"]} on {back["exact_inputs"]} exact starts. These are the source validation layouts. Separate tests on layouts 18 and 34 measure the effect of training on expert corrections.',
                    "","[All four trajectories and strict prefix checks](../correction/handoff_audit.json)",""])
    if (root/"slip/registration.json").is_file():
        section("Does seeing a disturbed grasp change the right action boundary?",
                "All forty spatial and object starts are enrolled. After a goal object rises 25 mm in a confirmed grasp, the simulator briefly reduces friction and exerts a finite sideways force. The control uses the same policy’s actual clean-scene replan times until its clean run ends. From then on both use the live clock. The policy sees its usual images and proprioception. Each comparison keeps its own motor, starting scene and disturbance sign.",
                [("Live geometry / its own clean timing","Lift disturbance / turn vs own clean timing","nominal"),
                 ("Live direct gate / its own clean timing","Lift disturbance / direct vs own clean timing","nominal"),
                 ("Live geometry / fixed 8","Lift disturbance / turn vs fixed","nominal")])
        slips=read("slip/verified.json").get("groups",{})
        if slips:
            out.extend(["The robot can recover even while a pre-recorded clock requests plans. At every request its motor still sees the current images. A physical drop here requires loss of bilateral contact and at least 10 mm downward movement in the same observed frame.", "",
                        "| Clock and motor | Verified drops | Reacquired after dropping | Whole goals |", "|---|---:|---:|---:|"])
            for mode,label in (("turn","Geometric"),("direct","Direct"),("fixed","Fixed")):
                for key,clock in (("live","live"),("borrowed","clean-scene clock")):
                    if key in slips[mode]:
                        g=slips[mode][key]
                        out.append(f'| {label}, {clock} | {g["dropped_10mm"]} | {g["reacquired_after_drop"]} | {g["goal"]}/40 |')
            out.extend(["", "[Verified force history, contact loss, reacquisition and final goal for every start](../slip/verified.json) · [Watch the grasp and subsequent recovery](index.html?study=After%20a%20verified%20lift%20%C2%B7%20turn%20timing)",""])
    if (root/"calendar/registration.json").is_file():
        section("Can a schedule from one scene transfer to another?",
                "The released π0.5 motor solved all 80 earlier starts when given geometric replan times from a different layout of the same task. This motivated a prospective replication on layouts 15 and 42, with a new noise draw. All training, source-tape choices and controls were sealed before entering either layout. A rotated tape uses the same duration sequence starting at a different interval.",
                [(name,"New layouts, released geometric tape vs "+tag,"nominal") for name,tag in (
                    ("Transferred geometric timing / fixed 8","fixed8"),("Transferred geometric timing / fixed 10","fixed10"),
                    ("Transferred geometric timing / rotated tape","rotated_turn"),("Transferred geometric timing / direct-gate tape","tape_direct"),
                    ("Transferred geometric timing / live geometry","live_turn"))])
    fork=read("credit/heldout/grade.json")
    if fork and "full_turn/source_calibrated" in fork["scores"]:
        scores=fork["scores"]
        first=scores["always_now"]["eligible"]
        out.extend(["## Can one boundary change the whole task?","",
                    f"At {first['rows']} verified decision points we ran both futures from the same observed history. Moving the replan earlier changed the terminal goal on {first['informative']} of them. Always choosing earlier solved {first['earlier']} and always waiting solved {first['delayed']}. With advance knowledge of both outcomes the ceiling was {first['upper']}.",
                    "",f"The fully trained geometric rule achieved {scores['full_turn/source_calibrated']['eligible']['goals']} goals and the fully trained direct rule achieved {scores['full_direct/source_calibrated']['eligible']['goals']}. The evaluation changes one decision per fork. Of the 215 eligible decisions, 168 occurred after the ten-tick interval used by the parent policy. These trials measure the value of a deliberately extended plan. Separate deployments measure repeated decisions under each clock’s own behaviour.",
                    "", "[Fork outcomes and all source-selected controls](../credit/heldout/grade.json) · [Synchronized whole-task recordings](../credit/reader/live/index.html)",""])
    fresh = read("credit/onpolicy/confirmation/summary.json")
    exposure = read("credit/training_exposure.json").get("stages", {})
    if fresh.get("complete") == 112 and exposure:
        out.extend(["## What did binary task reward actually teach?", "",
                    "We cloned a simulator state, requested a new plan in one branch and kept the old plan in the other. A different final outcome gives the optimizer a preference between the two decisions. Repeating one such example adds optimizer updates. It adds no new physical experience.", "",
                    "| Source of training states | Distinct informative forks | Starting scenes represented | Instructions represented |", "|---|---:|---:|---:|"])
        for k, label in (("middle_single_fork", "Initial intervention collection"), ("middle_own_visits", "After adding visits from the learned policies")):
            e = exposure[k]
            out.append(f'| {label} | {e["informative_available"]} | {e["informative_starting_scenes"]} | {e["informative_instructions"]} |')
        out.extend(["", "On sixteen fresh starting scenes (layouts 13 and 47), all policies shared the same frozen motor trained for 2,400 updates. True and masked refer to the added on-policy outcome signal. Each variant used its source-selected checkpoint. The true geometric arm selected the original checkpoint before any additional updates.", "",
                    "| Timing rule | Initial | Added true goal information | Added goal information masked |", "|---|---:|---:|---:|"])
        for k, label in (("direct", "Direct"), ("turn", "Geometric")):
            goals = [fresh["arms"][prefix+k]["goals"] for prefix in ("initial_", "new_return_", "masked_")]
            out.append(f'| {label} | {goals[0]}/16 | {goals[1]}/16 | {goals[2]}/16 |')
        out.extend(["", f'A fixed ten-tick clock with the same motor solved {fresh["arms"]["fixed10"]["goals"]}/16. The paired outcomes establish how sparse the reward information was in this experiment. A second experiment fixes the motor at 9,600 training updates and uses a new layout.', "",
                    "[Every optimizer-exposure count](../credit/training_exposure.json) · [All seven reserved treatments](../credit/onpolicy/confirmation/summary.json) · [Mature motor experiment](../credit/mature/registration.json)", ""])
    mature=read("credit/mature/summary.json")
    if mature.get("matched_starts")==40:
        out.extend(["## What changes when every clock gets a competent action motor?", "",
                    "All seven arms used the same frozen motor trained for 9,600 updates. We collected real paired futures on independent source scenes and compared asking for a fresh plan immediately with waiting. Eighteen source fitting interventions changed the eventual binary goal. True and masked training used the same pairs and 60 optimizer updates. The native test ran these prespecified 60-update checkpoints. A separate source-only selection would have chosen zero updates for both genuine clocks.", "",
                    "| Timing over the same motor at layout 33 | Goals / 40 | Paid plans | Calls per 100 controls |","|---|---:|---:|---:|"])
        for key,label in (("fixed10","Fixed ten"),("warm_direct","Initial direct"),("masked_direct","Direct with added goal signal masked"),("true_direct","Outcome-trained direct"),("warm_turn","Initial geometric"),("masked_turn","Geometry with added goal signal masked"),("true_turn","Outcome-trained geometry")):
            v=mature["arms"][key]
            out.append(f'| {label} | {v["goals"]} | {v["calls"]:,} | {v["calls_per_100"]:.2f} |')
        out.extend(["","The geometric clock rescued four starts against fixed and lost none. Only four starts were discordant (two-sided exact paired sign test p = 0.125). Against the outcome-trained direct gate it rescued six and lost none (p = 0.03125). Against masked geometric training it rescued three and lost one (p = 0.625). These exploratory pairwise tests have no multiplicity adjustment. All seven arms scored zero on the ten withheld long instructions.", "",
                    "[All terminal outcomes and physical stages](../credit/mature/summary.json) · [Independent verification](../credit/mature/verified.json)", ""])
    repeat_reward=read("credit/mature_replication/summary.json")
    if repeat_reward.get("matched_core_starts")==80:
        aa,bb=repeat_reward["layouts"]
        out.extend(["### Does the outcome-trained clock repeat on two fresh layouts?", "",
                    "After the layout-33 result, we froze the same checkpoints and thresholds. The two fresh layouts were selected before either was rendered. The final arm runs the same geometric motor with its own instruction’s timing from the other layout. Every arm sees the current cameras whenever it requests an action plan.", "",
                    f"| Timing | Layout {aa}, goals / 40 | Layout {bb}, goals / 40 | Combined | Paid calls per 100 controls |",
                    "|---|---:|---:|---:|---:|"])
        labels={"fixed10":"Fixed ten","true_turn":"Outcome-trained geometric","masked_turn":"Geometric, added goal signal masked",
                "true_direct":"Outcome-trained direct","masked_direct":"Direct, added goal signal masked"}
        for name,stats in repeat_reward["arms"].items():
            if "all" not in stats:continue
            x=stats["all"]
            out.append(f'| {labels.get(name,"Geometric, other-layout timing")} | {stats[f"layout_{aa}"]["goals"]} | {stats[f"layout_{bb}"]["goals"]} | {x["goals"]}/{x["n"]} | {x["calls_per_100"]:.2f} |')
        if repeat_reward.get("contrasts", {}).get("true_turn_vs_reciprocal_turn"):
            out.extend(["", "On the two fresh layouts, live scene timing rescued seven episodes and lost two against borrowed timing at virtually the same planning rate. Five rescues included a target grasp and lift that the borrowed clock missed. Four instructions accounted for the net gains (exact instruction-level p = 0.125). At a strict budget of 20 paid plans, live geometry and fixed timing each solved 46/80. All six clocks failed the 20 withheld long-task starts.", ""])
        out.extend(["", "[Per-layout terminal results, paired differences and exact task-cluster tests](../credit/mature_replication/summary.json) · [Watch the six clock treatments](../credit/reader/replication/index.html)", ""])
    crossed=read("demonstrations/quota_cross/summary.json")
    if crossed:
        arms=crossed["results"]["unseen"]["arms"]
        out.extend(["## Does learned timing transfer on expert trajectories?","",
                    "These forty demonstrations span ten excluded instructions. Each clock receives the same motor’s outstanding plan and the same observed frames, with nearly equal total calls. The metric is mean absolute error on the expert’s six arm commands. Lower is better.","",
                    "| Action decoder | Fixed 10 | Direct timing | Geometric timing |","|---|---:|---:|---:|"])
        for mode,label in (("direct","Trained with direct timing"),("turn","Trained with geometric timing")):
            keys=["fixed/"+mode,"recipient/direct/"+mode,"recipient/turn/"+mode]
            out.append("| "+label+" | "+" | ".join(f'{arms[k]["task_mean"]["arm"]:.5f}' for k in keys)+" |")
        out.extend(["","Both adaptive clocks reduce error relative to fixed timing on both motors. Their crossed differences are small. This test measures imitation on recorded observations. Closed-loop goals are reported above.",
                    "", "[All three seeds, paired intervals and exact launch counts](../demonstrations/quota_cross/summary.json)",""])
    out.extend(["## Inspect the underlying experiment","","- [Side-by-side filmed robot and its requested cuts](index.html)",
                "- [Per-start table](paired_trials.csv) and [all paired comparisons](paired_summary.json)",
                "- [Temporal representation, camera features and physical grasp outcomes](../reader/index.html)",
                "- [Recorded native films, including wins for both timing rules](../native/reader/films/index.html)",
                "- [Donor horizon sensitivity](../native/donor_coverage.json) and [pre-perturbation comparison](../native/shift_sensitivity.json)",
                "- [How far the same motor actually moves after the two clocks first disagree](first_change.json)",
                "- [Measured terminal outcomes on paired physical counterfactuals](../credit/reader/index.html)",
                "- [Unmodified released motor and every paid control](../reference/reference_scores.json)",
                "- [Native task clauses replayed from the first half of the released benchmark](../reference/goal_replay_0.jsonl) and [second half](../reference/goal_replay_1.jsonl)",
                "- [Current physical coverage](status.json)",""])
    tmp=overview/"RESULTS.part";tmp.write_text("\n".join(out));tmp.replace(overview/"RESULTS.md")
    from markdown_it import MarkdownIt
    content=MarkdownIt("commonmark",{"html":False}).enable("table").render("\n".join(out))
    style="""body{background:#f4f2ec;color:#192527;font:16px/1.52 system-ui,sans-serif;margin:0}
main{max-width:1080px;margin:auto;padding:32px 5vw 60px}h1{font-size:clamp(2rem,5vw,3.4rem);line-height:1.05;letter-spacing:-.04em}
h2{margin:2.2em 0 .35em;font-size:1.5rem}p{max-width:86ch}img{max-width:100%;height:auto}a{color:#105950}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:9px 8px;border-bottom:1px solid #c7cdc5;text-align:right}th{background:#e2e9df}th:first-child,td:first-child{text-align:left}
@media(max-width:700px){table{display:block;overflow-x:auto;font-size:13px}}"""
    page=('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
          '<title>Action tokenisation · Results</title><style>'+style+'</style><main><a href="index.html">View paired robot recordings</a>'
          +content+'</main></html>')
    tmp=overview/"results.part";tmp.write_text(page);tmp.replace(overview/"results.html")


if __name__=="__main__":
    import sys
    markdown(Path(sys.argv[1]))

