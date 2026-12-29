"""Display follow-up tests only when their complete native outcomes are available."""
import json


def integrate(root, sections, parts):
    from short_instruction_findings import short_instruction_findings
    short_instruction_findings(root, sections, parts)
    from attention_findings import integrate_attention
    integrate_attention(root, sections, parts)
    camera = root / "encoder_ablation/motor_scores.json"
    if camera.exists():
        d = json.loads(camera.read_text())
        if d["complete"]:
            rows = []
            for section in ("familiar", "unseen", "goal", "spatial", "object"):
                g = d["groups"][section]["rates"]
                rates = [g[a] for a in ("ordered","static")]
                rows.append([section,*[f"{x['successes']} / {x['trials']}" for x in rates]])
            sections.append(dict(title="What did temporal camera training contribute?",
                note="Both full DINO backbones and visual heads started identically and received the same 96,000 image triplets in 6,000 updates. Both saw familiar motor-validation images during visual pretraining. Each of six new action policies trained on the same motor episodes and windows. Each trial here runs the robot to its native goal or time limit.",
                head=["Tasks","Temporal objective","Spatial and semantic objectives only"],rows=rows))
            g=d["groups"]["familiar"]
            a,b=(g["rates"][s] for s in ("ordered","static"))
            parts.append(dict(name="Attribution · temporal camera objective",color="mixed",
                text=f"The ordered camera solved {a['successes']}/{a['trials']} familiar trials. The equal-training control solved {b['successes']}/{b['trials']}. This isolates the combined triplet-straightening and pixel-pace objectives at one camera training seed. The action policy has three seeds per camera.",
                href="../encoder_ablation/motor_scores.json"))
    goal=root/"goal_binding/scores.json"
    if goal.exists():
        d=json.loads(goal.read_text())
        if d["complete"]:
            labels={"fixed/own":"Fixed clock", "direct/own":"Direct clock","turn/own":"Geometric clock","turn/other_clock":"Same geometric motor, other destination at clock only"}
            rows=[]
            for arm,label in labels.items():
                v=d["methods"][arm]
                rows.append([label,f"{v['requested']} / {v['n']}",v["other"],v["timeout"],f"{v['both_instructions_reached_their_own_goal']} / {v['paired_world_seeds']}"])
            sections.append(dict(title="Two instructions, one physical starting state",
                note="The bowl can go to the stove or the plate. The bottle can go to the rack or the cabinet. Both destinations exist in every corresponding scene. A trial ends at the first destination or after 300 controls. Each method sees 12 world states under two instructions and three seeds. The last column counts paired trials where the robot could reach either requested destination from the identical world state.",
                head=["Policy","Requested first","Other first","Timeout","Both requests obeyed"],rows=rows))
            v=d["clock_language_only"];w=d["methods"]["turn/own"]
            parts.append(dict(name="Intervention · instruction at the boundary",color="mixed",
                text=f"Changing only the cutter’s destination instruction changed {v['changed_schedules']}/{v['comparisons']} schedules. Using the correct instruction at the cutter gained {v['correct_goal_gains']} requested destinations and lost {v['correct_goal_losses']}. The same motor always received the requested instruction. With identical observed histories, changing the instruction shifted the geometric replan probability by {w['average_abs_p_change']:.3f} on average. Its signed changes had mean cosine {w['mean_signed_turn_cosine']:.3f}.",
                href="../goal_binding/scores.json"))
    motion=root/"realized_motion.json"
    if motion.exists():
        d=json.loads(motion.read_text())["20Hz/familiar"];turn=d["fields"]["free_turn_deg"]["average_case_value"]
        speed=d["fields"]["peak_hand_speed_mm_s"]["average_case_value"]
        parts.append(dict(name="Does INERTIA smooth the real hand path?",color="mixed",
            text=f"Across {d['comparable_moving_instants']:,} corresponding free-flight instants in 180 familiar trial triplets, matched for speed, mean per-trial hand turns were {turn['v1c']:.2f}° with INERTIA, {turn['raw']:.2f}° with raw DINO and {turn['ema']:.2f}° with averaged DINO. The average within-trial 95th-percentile hand speeds were {speed['v1c']:.0f}, {speed['raw']:.0f} and {speed['ema']:.0f} mm/s. The sizable task-success difference coexists with similar motion on this physical measure.",
            href="../realized_motion.json"))
    gentle=root/"joint/gentle_transfer/scores.json"
    if gentle.exists():
        d=json.loads(gentle.read_text());r=d["results"]
        def count(model,desc):
            vals=r[model+"/natural"][desc]["grip_selected"]
            return sum(v["points"] for v in vals.values())
        a=r["turn_ensemble/natural"]["signed_turn"]["grip_selected"]
        n=sum(v["pairs"] for v in a.values())
        parts.append(dict(name="Replication · smaller changes in grip",color="mixed",
            text=f"All {d['query_rows']} new recordings passed the input checks. In {n} pairs grip friction changed whether the object was held. Signed turns from the geometric motor ranked {count('turn_ensemble','signed_turn'):.0f}/{n} correctly. Signed turns from the direct motor ranked {count('direct_ensemble','signed_turn'):.0f}/{n}, and its entire latest motor state ranked {count('direct_ensemble','motor_state'):.0f}/{n}. Only {a['newtask']['pairs']} informative pairs came from acquisition-held-out instructions.",
            href="../joint/gentle_transfer/scores.json"))
    alias=root/"clock/alias_check.json"
    if alias.exists():
        d=json.loads(alias.read_text());r=d["results"]["prefix_turn"]
        zero=r["identical_sensors_identical_timestamp"];natural=r["natural"]
        parts.append(dict(name="Control · can a stationary instant bend?",color="mixed",
            text=f"The separate clock attached to π0.5 masks duplicate times and uses elapsed time. Its ordinary geometric head produced maximum bend {zero['max_bend']:.3f} when all image, robot, command and time inputs were identical across the window ({zero['n']} evaluations). Natural histories had median bend {natural['median_bend']:.3f}. In the original joint ACT, eight copies of one instant instead produced 0.842 and 0.854 on two native episodes. That difference localizes a sequence-position artifact to a particular implementation.",
            href="../clock/alias_check.json"))
    partsfile=root/"joint/representation_parts/scores.json"
    if partsfile.exists():
        import numpy as np
        d=json.loads(partsfile.read_text())
        def across(model):
            return np.mean([np.mean([r["medians"] for r in d["binding"][f"{model}_{seed}"]],axis=0) for seed in (11,22,33)],axis=0)
        ratio,_,learned,goal,*_=across("turn")
        parts.append(dict(name="Which stream actually bends?",color="positive",
            text=f"On eight recorded bowl and bottle trajectories, the geometric mixer’s learned contribution moved {ratio:.1f} times as far per tick as its camera input, using the median within each tape. Its signed turn had cosine similarity {learned:.3f} with the final enriched turn. Switching only the destination yielded {goal:.3f} similarity between the two final turns. The mixer strongly shapes the geometry while preserving much of its direction across these competing goals.",
            href="../joint/representation_parts/scores.json"))
    context=root/"joint/plan_context/summary.json"
    if context.exists():
        d=json.loads(context.read_text())
        names={"reference_fixed6":"Reference fixed-six policy","blind_direct_learned":"Direct gate, plan hidden","visible_direct_learned":"Direct gate, plan visible","blind_turn_learned":"Geometric timing, plan hidden","visible_turn_learned":"Geometric timing, plan visible","visible_signed_learned":"Plan-conditioned signed turn","visible_signed_no_alignment":"Same motor, direction comparison removed","visible_signed_duration":"Same motor, randomized durations"}
        rows=[]
        for key,label in names.items():
            a=d["outcomes"][key]
            rows.append([label,*[f"{a[q]['success']}/{a[q]['n']}" for q in ("familiar","unseen")],f"{100*a['all']['calls']/a['all']['steps']:.1f}"])
        sections.append(dict(title="Does showing the mixer the remaining plan help?",
            note="The visible model receives the ordered commands still queued for execution. The signed variant predicts the direction a successful continuation should take and measures agreement with the observed visual change. The alignment intervention disables that comparison in the same trained motor.",
            head=["Timing policy","Familiar solves","Long, withheld solves","Calls per 100 controls"],rows=rows))
        v=d["outcomes"]
        def solved(k):return v[k]["all"]["success"]
        parts.append(dict(name="Plan context · can the robot use the direction of change?",color="mixed",
            text=f"Across {d['native_trajectories']:,} native trajectories and {d['distinct_starts']} distinct starts, plan-conditioned signed timing solved {solved('visible_signed_learned')}/240. The same motor solved {solved('visible_signed_no_alignment')}/240 with its directional comparison disabled and {solved('visible_signed_duration')}/240 with randomized durations. A direct gate seeing the same remaining commands solved {solved('visible_direct_learned')}/240.",
            href="../joint/plan_context/summary.json"))

    long_score=root/"long_geometry/long_scores.json"
    if long_score.exists() and (root/"long_geometry/verified.json").exists():
        d=json.loads(long_score.read_text())
        labels={"original_parent":"Original ACT","stock":"Long-task trained ACT","fixed":"Fixed clock","direct":"Direct clock","turn":"Geometric clock","duration_draw":"Geometric motor with random durations"}
        rows=[]
        for rule,label in labels.items():
            cells=[]
            for exposure in ("exposed","withheld","familiar"):
                g=d["groups"][exposure][rule]
                cells.append(f"{g['solves']}/{g['n']}")
            rows.append([label,*cells])
        sections.append(dict(title="What changes when the motor learns long instructions?",
            note="Two complementary training folds put each of ten long instructions in both roles. Each trained policy saw demonstrations from five long instructions. The original ACT provides one common reference across both columns. Each fold also tests retention on three familiar starts. All arms used the same camera and native task goals.",
            head=["Policy","Long, seen during training","Long, held out","Familiar retention"],rows=rows))
        comparison=d["contrasts"]["withheld"]["turn/fixed"]
        parts.append(dict(name="Long instructions · transfer after substantial motor training",color="mixed",
            text=f"Across {d['physical_rollouts']} physical rollouts, every instruction was evaluated both with and without motor demonstrations for that instruction. On the held-out instructions geometric timing gained {comparison['wins']} and lost {comparison['losses']} versus the matched fixed clock in {comparison['n']} paired runs.",
            href="../long_geometry/long_scores.json"))
    physical=root/"physical_time/native_summary.json"
    if physical.exists():
        d=json.loads(physical.read_text())
        labels={"legacy_turn/turn":"Original geometry","ordinal_seconds_turn/dynamic":"Slot positions, corrected seconds","elapsed_turn/dynamic":"Elapsed positions","physical_fixed/fixed":"Physical-time fixed","physical_direct/dynamic":"Physical-time direct","physical_turn/dynamic":"Physical-time geometry, revised path","physical_turn/duration_draw":"Same motor, random durations","emitted_turn/dynamic":"Physical-time geometry, emitted path","emitted_turn/duration_draw":"Same emitted-path motor, random durations"}
        rows=[]
        for key,label in labels.items():
            v=d["outcomes"][key]
            rows.append([label,*[f"{v[k]['success']}/{v[k]['n']}" for k in ("familiar","withheld")],f"{v['all']['calls_per_100_controls']:.1f}"])
        sections.append(dict(title="Does a physically consistent clock improve task success?",
            note="Each clock uses two launches in a completed twelve-control block. The revised path re-reads earlier observed frames in light of the newest observation. The emitted path connects the actual newest representation at successive control ticks. Each learned curve has its own randomized duration control.",
            head=["Clock","Familiar solves","Held-out long solves","Calls per 100 controls"],rows=rows))
        v=d["paired"]["trained_turn_vs_direct"]["all"]["goal"]
        parts.append(dict(name="Physical time · geometric versus direct decisions",color="mixed",
            text=f"On the same {v['n']} native trials, the physical-time geometric clock solved {v['a']} and the direct clock solved {v['b']}. Geometry gained {v['wins']} individual trials and lost {v['losses']}. The task-cluster interval for the success difference was {v['task_cluster_ci95_points'][0]:+.1f} to {v['task_cluster_ci95_points'][1]:+.1f} points.",
            href="../physical_time/native_summary.json"))
    readout=root/"encoder_ablation/motion_readout"
    if (readout/"paired_scores.json").is_file():
        diff=json.loads((readout/"paired_scores.json").read_text())
        data=json.loads((readout/"scores.json").read_text())
        vals=diff["unseen_1"]["hand_all"]
        rows=[]
        for arm,name in (("ordered","Ordered camera objective"),("static","Spatial and semantic objectives")):
            s=data["arms"][arm]["1"]["splits"]["unseen"];g=s["grades"]["vision"]
            rows.append([name,f"{s['geometry']['effective_rank']:.1f}",f"{100*s['geometry']['top_three_variance']:.1f}%",
                f"{g['all']['hand_mm']:.2f}",f"{g['fast_hand']['hand_mm']:.2f}",f"{g['fast_jaw']['aperture_mm']:.2f}"])
        sections.append(dict(title="Do fast movements and high-dimensional information survive?",
            note="From two exterior images 100 ms apart, an independent source-trained linear readout estimates the observed hand and finger displacement. The cameras saw identical training images. The test covers ten long instructions excluded from both camera pretraining and motor training. Fast means above the familiar-training 90th percentile for the measured hand or fingers. Effective rank is the squared sum of covariance eigenvalues divided by their sum of squares.",
            head=["Camera","Effective change rank","Top 3 variance","Hand error, mm","Fast hand error, mm","Fast finger error, mm"],rows=rows))
        parts.append(dict(name="Camera calibration · motion on held-out tasks",color="mixed",
            text=f"At {vals['frames']:,} matched frame pairs across {vals['tasks']} unexposed tasks, visual estimates of measured 100 ms hand displacement had mean errors of {vals['ordered_mm']:.2f} mm for the ordered objective and {vals['static_mm']:.2f} mm for its matched control. The paired task-level difference ranged from {vals['task_interval_mm'][0]:+.2f} to {vals['task_interval_mm'][1]:+.2f} mm in the 95% interval. Results use all 2,304 camera coordinates.",
            href="../encoder_ablation/motion_readout/paired_scores.json"))
    solver=root/"encoder_ablation/substep"
    if (solver/"figure.sha256").is_file():
        d=json.loads((solver/"scores.json").read_text());s=d["arm_summary"]
        dt=1000*next(iter(d["audits"].values()))["solver_dt"]
        rows=[]
        for arm,label in (("hand","Measured hand"),("dino","Released DINO"),("ordered","Ordered INERTIA"),("static","Spatial and semantic control")):
            for prec in (("",) if arm=="hand" else ("fp32","bf16")):
                prefix=arm+("/"+prec if prec else "")
                vals=[s[f"{prefix}/moving_straight/{h}"] for h in d["solver_steps"]]
                rows.append([label,prec or "Measured",*[f"{v['mean_episode_degrees']:.1f}°" if v["mean_episode_degrees"] is not None else "Undefined" for v in vals]])
        sections.append(dict(title="Does a smooth physical path look smooth to the encoder?",
            note="We rendered the same trajectory at actual MuJoCo solver substeps inside each 50 ms control. An independently replayed twin verified that sampling did not alter solver states or native observations. The comparison averages angle within an episode and then across episodes. A direction requires a nonzero displacement on both sides. The full score record includes all instants, zero-displacement counts, and the moving-finger subset.",
            head=["Representation","Precision",*[f"{dt*h:.0f} ms" for h in d["solver_steps"]]],rows=rows))
        v=s["hand/moving_straight/1"];frame_count=sum(x["subframes"] for x in d["audits"].values())
        parts.append(dict(name="Camera geometry · actual 2 ms solver images",color="mixed",
            text=f"We collected {frame_count:,} lossless exterior observations across 16 native trajectories and evaluated three encoders at two numerical precisions. {v['instants']:,} center instants passed the common moving-straight hand check. A finite camera turn here measures how consistently successive visual changes point in the same direction during a measured motion.",
            href="../encoder_ablation/substep/scores.json"))
    credit=root/"clock/heldout_credit.json"
    if credit.exists():
        d=json.loads(credit.read_text());v=d["turn_labels"];c=d["summary"]["prefix_turn"];dr=d["summary"]["prefix_direct"]
        parts.append(dict(name="Task credit · replay the same decision both ways",color="mixed",
            text=f"Across {c['pairs']} paired continuations from {d['physical_reference_cases']} previously unexposed reference episodes, requesting a plan early saved {v['early_terminal_better']} tasks and spoiled {v['late_terminal_better']}. The other {v['ties']} tied. Among the decisive pairs, geometry picked the better timing {c['oracle_terminal_choices']:.0f} times, the direct gate {dr['oracle_terminal_choices']:.0f} times and always waiting {v['late_terminal_better']} times. Decisive task feedback was sparse with this motor.",
            href="../clock/heldout_credit.json"))
    precision=solver/"precision"
    if (precision/"verified.sha256").is_file():
        d=json.loads((precision/"scores.json").read_text());s=d["summary"]["ordered"]
        labels={"fp32":"FP32 computation and storage","fp32_store_fp16":"FP32 computation, FP16 storage","fp32_store_bf16":"FP32 computation, BF16 storage","bf16_compute":"Deployed BF16 computation, FP16 storage","fp16_compute":"FP16 computation and storage","bf16_trunk_fp32_readout":"BF16 backbone, FP32 spatial pooling and heads"}
        rows=[]
        for name,label in labels.items():
            r=s[name+"/moving_straight/25"];q=s[name+"/moving_straight/1"]
            rows.append([label,f"{q['mean_turn_degrees']:.1f}°",f"{r['mean_turn_degrees']:.1f}°",f"{r['mean_tangent_cosine_with_fp32']:.3f}",f"{100*r['signed_displacement_relative_rms_error']:.1f}%"])
        sections.append(dict(title="Which arithmetic preserves a robot’s observed direction?",
            note="The same ordered INERTIA checkpoint processes every image. Measurements use genuine 2 ms solver increments and 50 ms native control intervals. Eligible nearly straight hand motions are selected separately at each interval. Relative error compares each full camera displacement with its FP32 counterpart.",
            head=["Camera computation","Turn at 2 ms","Turn at 50 ms","50 ms direction cosine with FP32","50 ms relative RMS error"],rows=rows))
        a=s["fp32/moving_straight/25"];b=s["bf16_compute/moving_straight/25"];c=s["fp16_compute/moving_straight/25"]
        parts.append(dict(name="Precision · at the actual control frequency",color="positive",
            text=f"Across {a['instants']:,} matched moving-straight centers in 16 physical trajectories, the temporally trained camera turned {a['mean_turn_degrees']:.1f}° in FP32, {b['mean_turn_degrees']:.1f}° in deployed BF16 and {c['mean_turn_degrees']:.1f}° with FP16 computation. Those three runs used identical weights and images. The separate native-policy crossover evaluates the effect on task success.",
            href="../encoder_ablation/substep/precision/scores.json"))

    canonical=solver/"canonical_cadence"
    if (canonical/"verified.sha256").is_file():
        d=json.loads((canonical/"scores.json").read_text())["summary"]
        rows=[]
        for arm,label in (("ordered","Temporal objectives"),("static","Spatial and semantic objectives")):
            for fmt in ("fp32","bf16","fp16"):
                rows.append([label,fmt.upper(),*[f"{d[arm]['B64_'+fmt+'/'+str(h)]['angle']:.1f}°" for h in (1,8,25,50)]])
        sections.append(dict(title="Camera precision in the calibrated deployment shape",
            note="The matched-camera actors use 64 padded pictures per batch. On calibration frames this reproduces every stored training feature coordinate. The original eight-picture benchmark above is retained. Each time interval independently selects moving, nearly straight hand motion.",
            head=["Camera objective","Computation","2 ms","16 ms","50 ms","100 ms"],rows=rows))
        a=d["ordered"]
        parts.append(dict(name="Calibration · the deployment batch reproduces the precision gap",color="positive",
            text=f"At the native 50 ms interval the same learned camera turns {a['B64_fp32/25']['angle']:.1f}° in FP32, {a['B64_bf16/25']['angle']:.1f}° in BF16 and {a['B64_fp16/25']['angle']:.1f}° in FP16. The calibrated batch preserves the earlier observation that arithmetic affects adjacent-frame geometry.",
            href="../encoder_ablation/substep/canonical_cadence/scores.json"))

    time_design=root/"physical_time"
    if all((time_design/p).is_file() for p in ("reader/geometry.html","native_summary.json","clock_only/summary.json","report.md")):
        parts.append(dict(name="Open the interactive camera and geometry atlas",color="positive",
            text="Scrub 80 actual simulation tapes with the camera, task instruction and 3D paths side by side. Switch between the historical and physical-time actors, then compare the path revised within the observed window to the states emitted at successive decisions. The displayed axes use source-fitted PCA. The numeric turn uses all 2,304 dimensions.",
            href="../physical_time/reader/geometry.html"))

    if (root/"reader/solver-microscope.html").is_file():
        parts.insert(0,dict(name="Explore the same motion every two milliseconds",color="positive",
            text="Scrub a lossless exterior camera recording inside individual controls. Compare the measured hand, raw DINO and the two matched INERTIA cameras. Switch precision, sampling interval and display perspective while inspecting the geometry in the full embedding space.",
            href="solver-microscope.html"))
    transfer=root/"clock_transfer"
    if (transfer/"verified.json").is_file():
        d=json.loads((transfer/"transfer_scores.json").read_text());rows=[]
        labels={"fixed":"Frozen ACT, fixed ten","turn":"Full-space geometric clock","direct":"Direct gate","turn_draw":"Geometry’s source phase frequencies","direct_draw":"Direct gate’s source phase frequencies"}
        for key,label in labels.items():
            rate=d["rates"][key];suites=[d["suites"][s][key] for s in ("spatial","object","goal")]
            rows.append([label,f"{rate['solves']}/{rate['n']}",*[f"{r['solves']}/{r['n']}" for r in suites],f"{100*rate['calls']/rate['controls']:.1f}"])
        sections.append(dict(title="Can timing transfer when the motor already knows the task?",
            note="All five policies in each seed query the very same frozen 18,000-update ACT. It was trained on all 30 familiar instructions. Each clock learned from only 15. Every test task belonged to the opposite half. Two complementary folds cover 60 initial scenes. Every complete 20-control block has two plans. Randomized controls preserve source duration frequencies with the same candidate-by-candidate random draws.",
            head=["Clock on a common motor","Total solved","Spatial","Object","Goal","Calls per 100 controls"],rows=rows))
        v=d["contrasts"]["turn/direct"];a=d["rates"]
        parts.append(dict(name="Clock transfer · competent motor, held-out timing tasks",color="positive" if v["task_interval"][0]>0 else "mixed",
            text=f"Across 180 paired native outcomes, geometry solved {a['turn']['solves']}, direct timing {a['direct']['solves']}, and fixed timing {a['fixed']['solves']}. The geometry-specific random-duration control solved {a['turn_draw']['solves']}. Geometry gained {v['gains']} and lost {v['losses']} against the direct gate. Its paired task interval was {100*v['task_interval'][0]:+.1f} to {100*v['task_interval'][1]:+.1f} points.",
            href="../clock_transfer/transfer_scores.json"))
    chart=root/"camera_chart"
    if (chart/"geometry_scores.json").is_file():
        d=json.loads((chart/"geometry_scores.json").read_text());rows=[]
        for key,label in (("identity","Frozen static camera"),("bounded","Invertible chart, 2× bound"),("wide","Invertible chart, 64× bound")):
            z=d[key]["1"]["splits"]["unseen"]
            rows.append([label,f"{z['effective_rank']:.1f}",f"{100*z['top_three_fraction']:.1f}%",f"{z['hand_error_mm']:.2f}",f"{z['fast_aperture_error_mm']:.2f}"])
        sections.append(dict(title="What if the camera is required to preserve distinctions?",
            note="Hold the static camera fixed, then learn a smooth coordinate transform on every visual token from observed within-episode translation, rotation and finger motion. The bounded model preserves every pairwise distance within a factor of two before storage and motor projection. The wider model can change distances up to 64-fold. The reported effective rank and linear readout use the same 12,595 natural visual changes from ten held-out instructions.",
            head=["Camera coordinates","Effective change rank","First three directions","Hand error (mm)","Fast aperture error (mm)"],rows=rows))
        v=d["bounded"]["inverse_audit"]
        parts.append(dict(name="Representation · a recoverable motion chart",color="positive",
            text=f"The bounded map reconstructed the original 2,304-coordinate inputs with relative error {v['inverse_relative_l2']:.2g} on {v['frames']:,} unseen frames. Its held-out change rank was {d['bounded']['1']['splits']['unseen']['effective_rank']:.1f}, compared with {d['wide']['1']['splits']['unseen']['effective_rank']:.1f} for the more flexible map. The separate native controls test the usefulness of preserving those directions.",
            href="../camera_chart/geometry_scores.json"))
    if (chart/"static_comparison.json").is_file():
        d=json.loads((chart/"static_comparison.json").read_text());rows=[]
        for key in ("bounded","wide"):
            a=d[key+"/familiar"];b=d[key+"/unseen"]
            rows.append([key,f"{a['chart_solves']}/{a['n']}",f"{a['static_solves']}/{a['n']}",a['gains'],a['losses'],f"{b['chart_solves']}/{b['n']}",f"{a['exact_initials']}/{a['n']}"])
        sections.append(dict(title="Do richer invertible coordinates help the robot finish?",
            note="Three training seeds per camera use matching initial action parameters and all 18,000 training minibatches. The static camera supplied all chart inputs. Solves are complete native task outcomes at fixed ten-control cadence. The last column counts identical native state, both camera frames and measured robot state at reset against the cross-worker static reference.",
            head=["Chart","Familiar solves","Same static control","Gained","Lost","Long tasks","Exact familiar resets"],rows=rows))
        a=d["bounded/familiar"]
        parts.append(dict(name="Chart · closed-loop comparison against its static input",color="mixed",
            text=f"The bounded chart’s action policy solved {a['chart_solves']}/{a['n']} familiar trials. The original static camera with the same motor training solved {a['static_solves']}/{a['n']}. Compare this task result with the preserved rank and the exact inversion check.",
            href="../camera_chart/static_comparison.json"))

    cut=root/"single_cut"
    if (cut/"verified.json").is_file():
        d=json.loads((cut/"cut_scores.json").read_text());rates=d["rates"]
        rows=[]
        for k,label in (("late","Keep stock timing"),("early","Advance the designated cut"),("turn/base","Original geometric clock"),("direct/base","Original direct gate"),("turn/outcome_fit","Geometric clock trained on actual goal differences"),("direct/outcome_fit","Direct gate trained on actual goal differences"),("oracle","Choose after seeing both futures")):
            v=rates[k]
            rows.append([label,f"{v['expected_native_solves']:.2f}/240",", ".join(str(int(x)) for x in v["deterministic_solves_per_seed"])])
        sections.append(dict(title="When one replan changes, can actual task outcomes teach a transferable cut?",
            note="The two physical episodes differ in just one scheduled motor query. Both then resume the same schedule. Each pair supplies both outcomes, so the success expectation of a stochastic clock is exact on these recorded pairs. Each clock is evaluated on instructions withheld from both its imitation and its reward training. Three clock fits share one frozen motor and one panel of paired outcomes. The oracle provides the maximum available improvement for this intervention.",
            head=["Single-decision policy","Expected native solves","Deterministic solves by clock fit"],rows=rows))
        v=d["contrasts"]["turn/outcome_fit vs direct/outcome_fit"]
        parts.append(dict(name="Direct task credit · move one boundary in the same robot episode",color="positive" if v["paired_interval"][0]>0 else "mixed",
            text=f"Moving one boundary four ticks earlier rescued {d['early_wins']} of 240 trials and spoiled {d['late_wins']}. The other {d['ties']} tied. Across held-out instructions the goal-trained geometric clock had {rates['turn/outcome_fit']['expected_native_solves']:.1f} expected solves and the goal-trained direct gate {rates['direct/outcome_fit']['expected_native_solves']:.1f}. Their paired task interval for the difference was {100*v['paired_interval'][0]:+.1f} to {100*v['paired_interval'][1]:+.1f} percentage points.",
            href="../single_cut/cut_scores.json"))

    for mode,description in (("rescue","saved"),("spoil","spoiled")):
        record="one-cut-"+mode+".rrd"
        if (root/"reader"/record).is_file():
            parts.append(dict(name="Rerun · one earlier boundary "+description+" a bowl placement",color="mixed",
                text="The two tapes use the same motor, task, initial state and preceding commands. Inspect the camera, all 2,304 visual coordinates, the motor’s 12 × 192 mixed history, complete proposed and executed controls, named lift and goal. Both clocks resume their common schedule after the changed block.",
                href=record))
    optical=solver/"render_scale"
    if (optical/"verified.sha256").is_file():
        d=json.loads((optical/"scores.json").read_text());m=d["summaries"]
        rows=[]
        for arm,label in (("pixels","Input RGB"),("dino","Released DINO, full 13,056"),("dino2304","DINO, fixed random 2,304 projection"),("ordered","Temporal INERTIA, 2,304"),("static","Spatial and semantic camera, 2,304")):
            rows.append([label,*[f"{m[arm+'/'+k]['1']['angle']:.1f}°" for k in ("native","f256","f448","f896","rounded896")]])
        sections.append(dict(title="How much of the camera turn comes from sampled pixels?",
            note="All columns observe the same eight physical trajectories at 2 ms. The first is native 256-pixel rendering and integer preprocessing. The next three progressively increase render density and preserve fractional color during otherwise matched bicubic downsampling to 224. The last rounds just the final high-density image. All encoders run in FP32 and the same straight-hand instants qualify in every column.",
            head=["Signal","Native 256","256, fractional","448, fractional","896, fractional","896 then integer"],rows=rows))
        v=d["contrasts"]["dino/f896-f256/1"]
        parts.append(dict(name="Physics · re-render the very same simulator states",color="mixed",
            text=f"Changing only the renderer density and retaining fractional RGB moved raw DINO's 2 ms mean turn from {m['dino/f256']['1']['angle']:.1f}° to {m['dino/f896']['1']['angle']:.1f}°. The eight-task interval for the change was {v['interval'][0]:+.1f}° to {v['interval'][1]:+.1f}°. The direct native images and numerical simulation states reproduced the reference exactly. This isolates sensitivity to image formation while leaving learned visual sensitivity and actual occlusions in play.",
            href="../encoder_ablation/substep/render_scale/scores.json"))

    precision_native=root/"encoder_ablation/camera_precision"
    if (root/"encoder_ablation/camera_precision.complete").is_file():
        d=json.loads((precision_native/"scores.json").read_text());rows=[]
        for a,label in (("ordered","Temporal camera"),("static","Spatial and semantic camera")):
            for group in ("familiar","unseen"):
                v=d["groups"][group]["arms"][a];counts=v["rates"]
                b,f=counts["bf16"],counts["fp32"]
                rows.append([label,group,f"{b['successes']}/{b['trials']}",f"{f['successes']}/{f['trials']}",v["first_action_dose"]["changed"]])
        sections.append(dict(title="Does full-precision camera geometry help the very same trained motor?",
            note="Each matched pair uses the same trained camera weights, actor, physical start and 64-image padding. Only camera arithmetic changes. The two tracks can then issue different commands and enter different world states. Each actor was trained on the deployed BF16 camera features.",
            head=["Camera weights","Task exposure","BF16 native solves","FP32 native solves","Pairs with changed commands"],rows=rows))
        v=d["groups"]["familiar"]["arms"];o=v["ordered"]["rates"];s=v["static"]["rates"]
        parts.append(dict(name="Camera arithmetic · native consequences",color="mixed",
            text=f"On 180 familiar trials per arm, the temporal camera completed {o['bf16']['successes']} in its source BF16 format and {o['fp32']['successes']} in FP32. The spatial and semantic camera completed {s['bf16']['successes']} and {s['fp32']['successes']}. The control reuses every trained motor and measures actual native goals.",
            href="../encoder_ablation/camera_precision/scores.json"))

    fresh=root/"physical_time/fresh_replication/published.json"
    if fresh.is_file():
        d=json.loads(fresh.read_text());pop=d["populations"]
        labels={"fixed_trained_fixed":"Trained fixed, deployed fixed","turn_trained_fixed":"Trained geometric, deployed fixed","turn_trained_online":"Same geometric motor, deployed with adaptive timing"}
        rows=[]
        for subset,scope in (("strictly_fresh_35","35 previously unreferenced starts"),("all_40","All 40 starts including five fallbacks")):
            for k,label in labels.items():
                v=pop[subset]["outcomes"][k]
                rows.append([scope,label,*[f"{v[g]['goal']}/{v[g]['n']}" for g in ("all","familiar","withheld")],f"{100*v['all']['planner_calls']/v['all']['applied_commands']:.1f}"])
        sections.append(dict(title="Do the motor and timing effects repeat on fresh starts?",
            note="The roster was locked after the original result and before scoring these episodes. The pre-outcome exposure audit identified previously unreferenced starts on 35 instructions. Five fallback layouts had a prior record. Three locked training seeds reran each scene, with no weight or threshold changes.",
            head=["Initial scenes","Motor training and deployment","All solves","Familiar solves","Withheld long solves","Plans per 100 controls"],rows=rows))
        strict=pop["strictly_fresh_35"]["outcomes"];a,b,c=[strict[k]["all"]["goal"] for k in labels]
        parts.append(dict(name="Fresh physical states · separate motor training from live timing",color="mixed",
            text=f"On the 105 strictly fresh paired executions, a fixed-trained motor at fixed cadence solved {a}, a geometry-trained motor at the same cadence solved {b}, and that exact motor with its adaptive clock solved {c}. The earlier 240-run panel scored 89, 107 and 111 in the same order.",
            href="../physical_time/fresh_replication/published.json"))
    if (root/"encoder_ablation/motor_view/index.html").is_file():
        parts.append(dict(name="Watch the controlled cameras run all 240 paired starts",color="positive",
            text="Choose a task, initial scene and motor seed. Scrub four closed-loop recordings with the same motor-training schedule: two encoder objectives, crossed with two camera precisions. The displayed outcome is the simulator's whole-task goal.",
            href="../encoder_ablation/motor_view/index.html"))

    active=root/"clock/active_heldout_credit.json"
    if active.is_file():
        c=json.loads(active.read_text())
        a=json.loads((root/"clock/active_sampling_results.json").read_text())
        rr=[]
        for k,label in (("original","Original intervention set"),("random","Random extra opportunities"),("active","Large command-disagreement opportunities"),("all","All distinct extra opportunities")):
            d=c[k+"_prefix_turn"];e=c[k+"_prefix_direct"]
            sample=a[k]["new"] if k in a else None
            rr.append([label,sample["pairs"] if sample else 0,(sample["early_better"]+sample["late_better"]) if sample else 0,
                       f"{d['oracle_terminal_choices']:.0f}/{d['terminal_changes']}",f"{e['oracle_terminal_choices']:.0f}/{e['terminal_changes']}"])
        sections.append(dict(title="Can a better choice of training interventions supply stronger goal credit?",
            note="The active sampler chooses points where a new motor proposal most disagrees with the held commands. Random and active use equal training label counts and three optimization seeds. Both methods are judged on the same six informative decisions among 96 independently collected test pairs. Additional closed-loop deployment appears in the complete-task tables.",
            head=["Training set","New source pairs","New source pairs with altered goal","Geometric decisions correct","Direct decisions correct"],rows=rr))
        parts.append(dict(name="Training credit · disagreement between motor plans",color="mixed",
            text=f"Among {a['random']['new']['pairs']} new source decisions per selection rule, choosing by command disagreement yielded {a['active']['new']['early_better']+a['active']['new']['late_better']} different terminal outcomes. Random selection yielded {a['random']['new']['early_better']+a['random']['new']['late_better']}. On the six informative held-out decisions pooled geometry chose correctly {c['all_prefix_turn']['oracle_terminal_choices']:.0f} times, and the pooled direct gate {c['all_prefix_direct']['oracle_terminal_choices']:.0f} times.",
            href="../clock/active_heldout_credit.json"))

    local=solver/"local_map"
    if (local/"verified.sha256").is_file():
        d=json.loads((local/"scores.json").read_text());m=d["summary"];rows=[]
        for subject in ("object","observer"):
            for arm,title in (("dino","Raw DINO"),("ordered","Temporal INERTIA"),("static","Spatial and semantic camera")):
                vals=m[subject+"/"+arm]["fine"]["0.0005"]
                rows.append([subject,title,f"{100*vals['relative_error']:.1f}%",f"{vals['direction_cosine']:.3f}",f"{.5*vals['pose_rms_fraction_radius']:.2f} mm",f"{vals['min_max_singular_ratio']:.3f}"])
        sections.append(dict(title="Does one local linear map predict motion in new physical directions?",
            note="Estimate a local Jacobian by moving a free object or the observer along each of three world axes in eight scenes. Withhold twenty diagonal directions, then predict each high-dimensional feature change and recover the original 3D translation. All rows use a 0.5 mm physical offset and dense rendering. The object reference was raised 20 mm for vertical clearance. These controlled pose observations evaluate the representation independently of a policy.",
            head=["Moved body","Visual features","Forward relative error","Mean direction cosine","Inverse physical error","Weakest / strongest sensitivity"],rows=rows))
        z=m["object/ordered"]["fine"]["0.0005"];b=m["object/static"]["fine"]["0.0005"];r=m["object/dino"]["fine"]["0.0005"]
        parts.append(dict(name="Visual geometry · local linear response to an unseen direction",color="mixed",
            text=f"A three-axis measurement predicted the full visual change when the object moved diagonally with {100*z['relative_error']:.0f}% relative error for temporal INERTIA, {100*r['relative_error']:.0f}% for DINO and {100*b['relative_error']:.0f}% for the equally trained camera without temporal losses. Reconstructing that same 0.5 mm physical displacement from temporal INERTIA had {.5*z['pose_rms_fraction_radius']:.2f} mm mean scene-level RMS error.",
            href="../encoder_ablation/substep/local_map/scores.json"))
    two=solver/"second_view"
    if (two/"verified.sha256").is_file():
        d=json.loads((two/"scores.json").read_text());v=d["summary"];rows=[]
        for arm,title in (("dino","Raw DINO"),("ordered","Temporal INERTIA"),("static","Spatial and semantic camera")):
            for r in ("0.0005","0.002"):
                rates=[v[f"{arm}/{r}/{kind}"]["inverse_mm"] for kind in ("front","wrist","both","balanced")]
                rows.append([title,f"{1000*float(r):g} mm",*[f"{q:.3f}" for q in rates]])
        sections.append(dict(title="Does a second physical view recover local object motion?",
            note="The actual wrist and external cameras observe the identical 3D pose. All 424 physical configurations match across views. The score file records pixel agreement with the prior exterior capture. Both camera streams pass independently through the same frozen encoder. Raw concatenation keeps the learned units, and the balanced setting scales each view by its measured axial sensitivity before concatenation. Entries are mean scene-level RMS errors in mm on previously unmeasured diagonal offsets.",
            head=["Camera encoder","Physical offset","External only","Wrist only","Both cameras","Both, sensitivity balanced"],rows=rows))
        t=d["contrasts"]["ordered/0.0005/both-front"]
        parts.append(dict(name="Perception · one camera or two for 3D object motion?",color="mixed",
            text=f"On 0.5 mm object movements the temporal camera recovered the physical offset with {v['ordered/0.0005/front']['inverse_mm']:.3f} mm error from the exterior view and {v['ordered/0.0005/both']['inverse_mm']:.3f} mm from both views. Their paired eight-scene interval for the difference was {t['interval_mm'][0]:+.3f} to {t['interval_mm'][1]:+.3f} mm. These pose probes measure observability without retraining the motor.",
            href="../encoder_ablation/substep/second_view/scores.json"))

    policy_views = root / "dualview/comparison.json"
    if policy_views.is_file():
        d = json.loads(policy_views.read_text())
        def effect(record):
            if record is None:
                return "Unavailable"
            lo, hi = record["task_interval"]
            return f"{100*record['effect']:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]"
        rows = []
        for group, label in (("familiar","Familiar instructions"),("unseen","Withheld long instructions")):
            for target,title in (("success","Whole task"),("lift","Named target held above 25 mm")):
                r = d["groups"][f"{group}/all_starts/{target}"]
                c = r["counts"]; n = r["paired"]
                rows.append([label,title,*[f"{c[k]}/{n}" for k in ("ordered/repeat","ordered/dual","static/repeat","static/dual")],
                             effect(r["interaction"])])
        sections.append(dict(title="Does improved 3D observability from the wrist carry into action?",
            note=f"All four motors saw the same training episodes, action windows and per-seed initial parameters. The control duplicates the external camera in the wrist channels. Real wrist uses synchronized images and the same input width, goal, proprioception, actor and fixed ten-control cadence. {d['exact_across_four']} of 240 cross-camera initializations passed the four-way fingerprint and within-camera prefix checks. The table uses every registered start. The score file also reports the restricted results and the within-camera intervals. Interaction is the change from adding the wrist to the temporal camera minus the change from adding it to the spatial camera.",
            head=["Task exposure","Endpoint","Temporal, repeated exterior","Temporal, real wrist","Spatial, repeated exterior","Spatial, real wrist","Interaction, task 95% interval"],rows=rows))
        x = d["groups"]["familiar/all_starts/success"]; c = x["counts"]
        parts.append(dict(name="Camera to policy · real wrist against an equal-width exterior duplicate",color="mixed",
            text=f"Of {x['paired']} familiar trials per model, adding synchronized wrist images changed whole-task solves from {c['ordered/repeat']} to {c['ordered/dual']} on the temporal representation and {c['static/repeat']} to {c['static/dual']} on the spatial and semantic representation. Twelve trained ACT policies ran {d['total_native_rollouts']} complete native episodes.",
            href="../dualview/comparison.json"))

    if (root/"reader/two-camera-calibration.html").is_file():
        parts.append(dict(name="Interactive calibration · move an object under two cameras",color="positive",
            text="Choose any of eight scenes, two displacement scales and 26 world-space directions. Inspect the two synchronized photographs, amplified measured pixel changes, and 3D recovery error from each encoder.",
            href="two-camera-calibration.html"))
    scale=solver/"scale_transfer"
    if (scale/"verified.sha256").is_file():
        d=json.loads((scale/"scores.json").read_text())["summary"]
        table=[]
        for s,label in (("object","Object moves"),("observer","Camera moves")):
            for arm,model in (("dino","DINO"),("ordered","Temporal INERTIA"),("static","Spatial and semantic")):
                vals=d[f"{s}/{arm}/fine"]
                table.append([label,model,*[f"{100*vals[k]['relative_error']:.1f}%" for k in ("0.0005/0.0005","0.0005/0.0001","0.0001/0.0001")],f"{vals['0.0005/0.0001']['operator_cosine']:.3f}"])
        sections.append(dict(title="Does the same physical derivative work at smaller distances?",
            note="Fit the mapping from XYZ movement to every visual coordinate on positive and negative axis translations. Score on 20 unseen diagonal directions at the same or a different distance. Errors are relative to the measured visual change, averaged over eight scenes. The agreement column is the full-matrix cosine between the operators fit at 0.5 and 0.1 mm. The score archive includes all 16 scale combinations from 0.1 to 8 mm, with both dense and native rendering.",
            head=["Physical intervention","Encoder","Fit 0.5 / test 0.5 mm","Fit 0.5 / test 0.1 mm","Fit 0.1 / test 0.1 mm","Agreement between fitted derivatives"],rows=table))
        parts.append(dict(name="Physics · transfer the visual derivative to another scale",color="mixed",
            text="Temporal INERTIA’s local operator retained its direction better than raw DINO as the physical displacement shrank. The spatial and semantic training control also did so. All three encoders were less predictable at 0.1 mm than at 0.5 mm under dense rendering.",
            href="../encoder_ablation/substep/scale_transfer/scores.json"))

    from acquisition_stages import write_report
    attribution=write_report(root)
    if attribution:
        rows=[]
        for name,d in attribution.items():
            for stage,v in d["stages"].items():
                rows.append([name,stage.replace("first","comparator").replace("second","treatment"),v["pairs"],v["second_only_goal"],v["first_only_goal"],v["both_goal"]])
        sections.append(dict(title="Did the whole-task difference occur on pairs where both arms lifted the object?",
            note="Each row groups paired familiar trials by observed bilateral 25 mm held lift. The first method named in each comparison is the treatment. These groups are retrospective. The two arms can lift from different poses and at different times. Only the separate same-prefix continuation experiment holds that history fixed.",
            head=["Comparison","Named lift across the two rollouts","Matched trials","Treatment alone solved","Comparator alone solved","Both solved"],rows=rows))
        parts.append(dict(name="Task completion · locate the difference around acquisition",color="mixed",
            text="Compare actual whole goals on starts where both robots lifted the named target, where only one did, and where neither did. Fixtures have their own row.",
            href="../acquisition_stages.json"))
    fork=root/"encoder_ablation/lift_fork"
    if (fork/"verified.sha256").is_file():
        f=json.loads((fork/"scores.json").read_text());rows=[]
        for prefix,label in (("ordered","Temporal reached lift"),("static","Spatial reached lift"),("all","Both prefix sources")):
            g=f["groups"][prefix];r=g["strict"]
            rows.append([label,g["registered"],r["n"],r["ordered"],r["static"],r["ordered_only"],r["static_only"]," to ".join(f"{100*v:+.1f}"for v in r["task_interval"])+" pp"])
        sections.append(dict(title="Which motor completes the task from the very same lifted state?",
            note="At the next normal ten-tick plan request after a named target first reached a bilateral held lift of 25 mm, continue with the original encoder and motor or exchange both. The receiving motor sees its own encoding of the actual 12-frame history, the exact controls and the measured state. Only this diagnostic examines simulator contact. All three fit seeds and every familiar instruction at layout 31 were registered. The table restricts to fingerprint-verified common histories.",
            head=["Policy that reached the lift","Registered prefixes","Matched live forks","Temporal continuation solved","Spatial continuation solved","Temporal alone","Spatial alone","Temporal minus spatial, task interval"],rows=rows))
        z=f["groups"]["all"]["strict"]
        parts.append(dict(name="Causal follow-up · exchange the policy after a verified lift",color="mixed",
            text=f"From {z['n']} matched lifted histories the temporal-camera and ACT continuation finished {z['ordered']} tasks and the spatial-camera and ACT continuation finished {z['static']}. Each encoder was exchanged together with the motor trained on its features. {f['untouched_no_trigger']} of the {f['registered_prefixes']} original attempts had no eligible post-lift plan request.",
            href="../encoder_ablation/lift_fork/scores.json"))

    if (root/"reader/long-instructions.html").is_file():
        parts.append(dict(name="Long instructions · watch experience change the rollout",color="positive",
            text="Choose any of ten long instructions. Scrub identical layouts with geometric policies trained with or without that task. Compare the direct gate, fixed timing, random durations and stock ACT. Every film shows measured jaw aperture, applied gripper command, planner calls, named held lifts and goal predicates.",
            href="long-instructions.html"))
    direct_fixed=root/"physical_time/direct_fixed/published.json"
    if direct_fixed.is_file():
        data=json.loads(direct_fixed.read_text());rows=[]
        for key,title in (("main_80","Original 80 scenes"),("strictly_fresh_35","35 previously unreferenced scenes"),("all_40","40 replication scenes including fallbacks")):
            pop=data["populations"][key];out=pop["outcomes"]
            for scope in ("all","familiar","withheld"):
                vals=[out[arm][scope] for arm in ("fixed_fixed","direct_fixed","geometry_fixed")]
                rows.append([title,scope,*[f"{r['goals']}/{r['n']}" for r in vals]])
        sections.append(dict(title="Which timing objective trains the best motor at identical test cadence?",
            note="Each motor saw the same source inputs, actions, training windows and update budget. Native deployment always requested a new plan every six controls. These 360 newly executed direct-trained trials complete the three-way training comparison against the corresponding fixed and geometric actors. Training and fresh-layout replication have separate denominators.",
            head=["Panel","Task exposure","Fixed-trained motor","Direct-gate-trained motor","Geometry-trained motor"],rows=rows))
        d=data["populations"]["strictly_fresh_35"]["outcomes"];a,b,c=[d[arm]["all"] for arm in ("fixed_fixed","direct_fixed","geometry_fixed")]
        parts.append(dict(name="Training attribution · three motors executing the same fixed schedule",color="mixed",
            text=f"On {a['n']} fresh executions with the clock held fixed, the geometry-trained motor solved {c['goals']}, the direct-gate-trained motor {b['goals']} and the fixed-trained motor {a['goals']}. This comparison holds the native test cadence constant across all three independent fits.",
            href="../physical_time/direct_fixed/published.json"))

    common=root/"physical_time/common_hazards/published.json"
    if common.is_file():
        d=json.loads(common.read_text());rows=[]
        for k,title in (("physical_turn","Turn inside the current history"),("emitted_turn","Turn across successive live outputs")):
            v=d["modes"][k];q=v["adaptive_vs_common"]["all"];ci=q["task_cluster_ci95_points"]
            rows.append([title,q["n"],q["a"],q["b"],v["schedule_divergence_in_common_lifetime"],f"{q['delta_points']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"])
        sections.append(dict(title="Does looking at the current scene choose better cuts than a blind clock?",
            note="Both clocks draw exactly the same uniform random number at a candidate boundary. One condition uses the current enriched history to decide whether to replan. The other uses the empirical boundary probability at that plan age, estimated on source data. The motor and every applied command up to the first differing decision are held fixed.",
            head=["Geometric readout","Matched starts","Online geometry solved","Blind phase schedule solved","Different schedules","Difference in pp, 95% task interval"],rows=rows))
        parts.append(dict(name="Adaptive cuts · same random draws, same motor",color="negative",
            text="The within-window geometric clock changed 229 of 240 schedules relative to a blind source-matched clock. It solved 111 whole goals, compared with 114 for that clock. The emitted-state clock solved 108 versus 109 across the same 240 starts.",
            href="../physical_time/common_hazards/published.json"))
