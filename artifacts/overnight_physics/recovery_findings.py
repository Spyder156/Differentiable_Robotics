"""Report the recovery controller separately from the general-action timing clock."""
import json


def integrate_recovery(root,sections,parts):
    base=root/"encoder_ablation"
    def read(path):return json.loads(path.read_text())

    from sensor_findings import sensor_findings
    sensor_findings(root,sections,parts)
    native=base/"recovery_replication"
    if (native/"verified.json").exists():
        d=read(native/"scores.json")
        rows=[]
        for key,label in (("all","All"),("calibration_instructions","Represented instructions"),("heldout_instructions","Gate-held-out instructions")):
            r=d["groups"][key]["policies"]
            for a,b in (("turn/adapted/positive","Turn, adapted mixer"),("direct/adapted/positive","Direct, adapted mixer"),("turn/frozen/positive","Turn, frozen mixer"),("direct/frozen/positive","Direct, frozen mixer"),("carry","Always carry"),("retry","Always retry")):
                x=r[a];rows.append([label,b,f"{x['left_goals']}/{x['n']}",x["retries"],f"{x['stratified_budget_matched_expected_goals']:.1f}"])
        sections.append(dict(title="What did the calibrated recovery gates do on fresh physical layouts?",
            note="On each of nine instructions, two new layouts received each of five physical variations. The original 60-case calibration, three ACT fits, thresholds and utility weights were frozen. All decisions were sealed before measuring the branch goals. Both carry and retry ran on the same physical history, followed by twelve prespecified live policy executions.",
            head=["Instructions","Policy","Full task goals","Retries","Blind expected solves at same stratified budget"],rows=rows))
        g=d["groups"]["all"]["policies"];n=g["carry"]["n"]
        parts.append(dict(name="Fresh recovery · genuine carry and retry from the same state",color="mixed",
            text=f"Across {n} new conditions, the reward-adapted geometric gate solved {g['turn/adapted/positive']['left_goals']}, the direct gate {g['direct/adapted/positive']['left_goals']}, always carrying {g['carry']['left_goals']} and always retrying {g['retry']['left_goals']}. Inspect the matched futures and the twelve live checks.",
            href="../encoder_ablation/recovery_replication/reader/index.html"))

    area=base/"path_area"
    for cohort,table,tag in (("original","source_results.json","Historical physical forks"),("fresh","fresh_results.json","New physical layouts")):
        if not (area/table).exists():continue
        if cohort=="fresh" and not (area/"verified.json").is_file():continue
        a=read(area/table)["regions"]["all"];m=a["models"];rows=[]
        for spec,label in (("frozen","Action-pretrained mixer"),("adapted","Outcome-adapted mixer")):
            for model,title in (("current","Newest state"),("chord","Net displacement"),("turn","Signed turn"),("area","All oriented plane areas"),
                                ("chord_area","Chord and oriented area"),("ordered","Nine ordered states")):
                v=m[spec+"_"+model]["positive"]
                rows.append([label,title,f"{v['goals']}/{a['n']}",v["calls"],f"{v['within_instruction_perturbation_expected_goals']:.1f}" if "within_instruction_perturbation_expected_goals" in v else "Pending"])
        sections.append(dict(title=f"Does the motion inside an action window help? · {tag}",
            head=["Mixer","Trajectory feature","Whole task goals","Retries","Blind, matched within intervention"],rows=rows,
            note="Nine successive emissions each use twelve genuine observations available by that tick. A 192-coordinate path defines 18,336 oriented coordinate-plane areas. Reversing the path reverses their sign. All representations share the same 60-support ridge utility estimator, native branches and fixed source-only fitting procedure. The direct ordered-history control sees all nine emitted states."))
        parts.append(dict(name="Interior motion · compare every oriented area with the ordered path · "+tag,color="mixed",
            text=f"The frozen-mixer area readout solved {m['frozen_area']['positive']['goals']}/{a['n']}. The ordered-history readout solved {m['frozen_ordered']['positive']['goals']}/{a['n']}. Length, orientation and temporal order are evaluated separately.",
            href="../encoder_ablation/path_area/"+table))

    directory=base/"recovery_credit/equal_budget"
    for cohort,tag in (("original","Historical"),("fresh","Fresh")):
        p=directory/(cohort+".json")
        if not p.is_file():continue
        d=read(p)["groups"]["all"];rows=[]
        for k in ("turn/adapted","direct/adapted","path/frozen_area","path/frozen_ordered","path/adapted_area","path/adapted_ordered","path/adapted_chord","path/adapted_chord_area"):
            v=d["heads"][k];rows.append([k.replace("/"," · ").replace("_"," "),v["goals"],v["calls"],v["rescued"],v["spoiled"]])
        sections.append(dict(title=f"Which representation chooses the better scene for a regrasp at identical cost? · {tag}",
            note=f"Each method must retry exactly half the physical layouts of every instruction and perturbation. All have {d['calls']} retries in {d['n']} test conditions. Uniform selection within these cells yields {d['blind_expected']:.1f} expected goals. Selecting with access to both true futures would yield {d['oracle']}. This is a batch ranking diagnostic. The deployable single-episode rules have separate tables.",
            head=["Utility readout","Goals","Retries","Rescues versus carrying","Losses versus carrying"],rows=rows))
        parts.append(dict(name="Recovery allocation · identical call counts in every condition · "+tag,color="mixed",
            text=f"After holding instruction, perturbation severity and retry count fixed, the adapted path-area readout solved {d['heads']['path/adapted_area']['goals']} cases and the equally informed ordered-state readout solved {d['heads']['path/adapted_ordered']['goals']}.",
            href="../encoder_ablation/recovery_credit/equal_budget/"+cohort+".json"))

    fixed=base/"fixed_cutter"
    for cohort,tag in (("original","Original test histories"),("fresh","Fresh layouts")):
        p=fixed/(cohort+".json")
        if not p.exists():continue
        d=read(p);rows=[]
        for budget in ("positive","cell_half"):
            v=d["scores"][budget]["all"]["outcomes"]
            for kind in ("angle","signed"):
                cols=[v[kind+"/"+j] for j in ("intact","true","exchanged")]
                rows.append([budget.replace("_"," "),kind,*[f"{j['a']}/{j['n']} ({j['calls']} retries)" for j in cols]])
        sections.append(dict(title=f"Can reward place useful turns when the cutter is fixed? · {tag}",
            note="One experiment holds the angle threshold fixed at the original calibration median. The other freezes the 192-coordinate signed readout previously fitted on calibration cases. Only the mixer can change. The control exchanges the terminal rewards between two layouts of the same calibration task and perturbation. All gates use only camera, robot state, preceding action and goal at the registered decision opportunity.",
            head=["Call rule","Fixed cutter","Untouched mixer","Mixer trained on true return","Mixer trained on exchanged returns"],rows=rows))
        a=d["scores"]["positive"]["all"]["outcomes"]
        parts.append(dict(name="Fixed cutter · can the mixer learn where its path should turn? · "+tag,color="mixed",
            text=f"The very same angle rule led to {a['angle/intact']['a']} goals before mixer training, {a['angle/true']['a']} after training on actual branch rewards, and {a['angle/exchanged']['a']} after exchanging those rewards across calibration layouts. There were {d['actual_conditions']} tested conditions.",
            href="../encoder_ablation/fixed_cutter/"+cohort+".json"))


    modality=base/"modality_fork"
    if (modality/"verified.json").is_file():
        d=read(modality/"scores.json");rows=[]
        for cohort,label in (("original","Original 180"),("fresh","Fresh 90")):
            for k,name in (("fixed_angle","Fixed angle rule"),("fixed_signed","Fixed signed rule"),("adapted_turn","Adapted signed turn"),("adapted_direct","Adapted direct gate")):
                v=d["groups"][k][cohort+"/all"]["outcomes"]
                rows.append([label,name,*[v[m]["goals"] for m in ("actual","nominal","video_only","robot_only","arm_only","fingers_only")]])
        sections.append(dict(title="Which input told the mixer whether a regrasp was useful?",
            note="Every perturbed scene has a nominal sibling with the identical instruction, layout, timestamps and twenty preceding commands. Cross the actual video and actual robot measurements with their nominal counterparts. ‘Only’ identifies the stream allowed to differ from that sibling. The other inputs stay present. Each new choice receives the originally measured branch outcome of the recipient scene. This sensitivity analysis used frozen weights and was designed after seeing the primary results.",
            head=["Panel","Head","Actual sensors","All nominal","Only picture varies","Only robot varies","Only arm varies","Only fingers vary"],rows=rows))
        g=d["groups"]["adapted_turn"]["fresh/all"]["outcomes"]
        parts.append(dict(name="Sensory evidence · separate what the camera and gripper contributed",color="mixed",
            text=f"On 90 fresh states the geometric gate solved {g['actual']['goals']} using all real inputs. Letting only exterior video vary from its matched nominal sibling yielded {g['video_only']['goals']}; letting only the two measured fingers vary yielded {g['fingers_only']['goals']}. The latter changed {g['fingers_only']['changed_calls_vs_actual']} individual gate choices. Matching the total does not imply identical action sequences.",
            href="../encoder_ablation/modality_fork/scores.json"))

    if (root/"reader/same-motion.html").is_file():
        parts.append(dict(name="Same motion, opposite consequence · inspect matching physical runs",color="mixed",
            text="Watch all 28 nominal and perturbed pairs in which the better next action reverses. Inspect the same applied commands, measured finger widths, both camera views, actual utility predictions and both physical outcomes in each scene.",
            href="same-motion.html"))
