"""Combine independently fit seeds on shared native states and preserve all paired metrics."""
import collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from bank import R
from observer import SPECS
from evaluate import EVENTS
from score_recovery import contrast
from train import savejson


def paired(scores,truth,pairs,tasks):
    p=np.asarray(pairs,dtype=int).reshape(-1,2);a,b=p.T
    v=truth[a]!=truth[b];a,b=a[v],b[v]
    s=(scores[a]-scores[b])*(truth[a]-truth[b])
    return np.where(s>1e-6,1.,np.where(s< -1e-6,0.,.5)),tasks[a]


def diff(a,b,task):
    if not len(a):return None
    names=sorted(set(task));n=np.array([np.sum(task==k) for k in names])
    delta=np.array([np.sum((a-b)[task==k]) for k in names]);rng=np.random.default_rng(225)
    q=rng.integers(len(names),size=(3000,len(names)));v=delta[q].sum(1)/n[q].sum(1)
    return dict(n=len(a),tasks=len(names),first=float(a.mean()),second=float(b.mean()),difference=float((a-b).mean()),
                cluster95=np.quantile(v,[.025,.975]).tolist(),
                per_task={k:[float(a[task==k].mean()),float(b[task==k].mean()),int((task==k).sum())] for k in names})


def recognition(manifest,inv):
    res={}
    for split in ("newlayout","newtask"):
        rows=[v for v in manifest if v["split"]==split];ids=[r["id"] for r in rows];key={i:j for j,i in enumerate(ids)};tasks=np.array([r["task_name"] for r in rows]);truth=np.array([inv["y"][i] for i in ids],int)
        eligible={k:[] for k in ("all","offset","hidden","arm5_finger1","arm1_finger0p25")}
        for r in inv["pairs"]:
            if r["split"]!=split:continue
            pair=[key[r["nominal_id"]],key[r["id"]]];eligible["all"].append(pair)
            eligible["offset" if r["mode"].startswith("offset") else "hidden"].append(pair)
            for n,a,b in [("arm5_finger1",5,1),("arm1_finger0p25",1,.25)]:
                if r["decision_wrist_delta_mm"]<a and r["decision_finger_delta_mm"]<b:eligible[n].append(pair)
        joint={};details={};records={};all_scores={}
        for mode in SPECS:
            seeds=[];info=[]
            for seed in (11,22,33):
                folder=R/"scores"/split/(mode+"_s"+str(seed))
                with np.load(folder/"scores.npz") as f:
                    assert f["ids"].tolist()==ids
                    assert np.array_equal(f["decision_y"][:,0].astype(int),truth)
                    seeds.append({k:f[k].astype(float) for k in f.files if k!="ids"})
                info.append(json.loads((folder/"summary.json").read_text()))
            all_scores[mode]={k:np.mean([s[k] for s in seeds],axis=0) for k in seeds[0] if all(k in s for s in seeds)}
            scores=all_scores[mode]
            records[mode]={}
            for k,p in eligible.items():
                vals,ts=paired(scores["decision"],truth,p,tasks);records[mode][k]=(vals,ts)
            details[mode]=dict(events={},per_seed_pair=[r["events"]["decision"]["paired"]["concordance"] for r in info],
                               full_dimensional=[r["full_dimensional"] for r in info],query=[r["same_episode_alternative_query"] for r in info],
                               substitutions=info[0]["sensor_interventions"],max_padding=max(r["future_padding_max_abs"] for r in info))
            for ev in EVENTS:
                now,ts=paired(scores[ev],truth,eligible["all"],tasks);earlier,_=paired(scores[ev+"_past"],truth,eligible["all"],tasks)
                details[mode]["events"][ev]=dict(auc=float(roc_auc_score(truth,scores[ev])),brier=float(np.mean((truth-scores[ev])**2)),paired=diff(now,np.full_like(now,.5),ts),
                        earlier=diff(earlier,np.full_like(earlier,.5),ts))
        for other in SPECS:
            joint[other]={k:diff(records["prefix_all"][k][0],v,ts) for k,(v,ts) in records[other].items()}
        s=all_scores["prefix_all"];t=all_scores["causal_all"];p=eligible["all"]
        j,tasks1=paired(s["decision_past"],truth,p,tasks);i,_=paired(s["close_past"],truth,p,tasks);k,_=paired(t["decision_past"],truth,p,tasks)
        res[split]=dict(n=len(ids),distinct_tasks=len(set(tasks)),positives=int(truth.sum()),models=details,comparisons_to_prefix=joint,
                improvement_for_earlier_token=diff(j,i,tasks1),retrospective_over_causal=diff(j,k,tasks1))
    return res


def fmt(v):
    return "—" if v is None else f"{100*v:.1f}%"

def metric(entry):
    if entry is None:return "—"
    return fmt(entry["first"])


def main():
    manifest=[json.loads(s) for s in (R/"manifest.jsonl").read_text().splitlines()]
    data=json.loads((R/"physics_inventory.json").read_text());phys=data["summary"]
    inv=dict(y={e["id"]:int(e["held_by_decision"]) for e in data["episodes"]},pairs=data["pairs"])
    re=recognition(manifest,inv);turns={};lat={}
    strat=json.loads((R/"stratified/results.json").read_text())["held_out"]
    for p in (R/"turn_retrieval").glob("*.json"):
        d=json.loads(p.read_text());turns.setdefault(d["split"],{})[d["rep"]]=d["tests"]
    ensemble=json.loads((R/"turn_ensembles/summary.json").read_text())
    for p in (R/"latency").glob("*.json"):
        d=json.loads(p.read_text());lat.setdefault(d["split"],{})[d["mode"]]=d["timing"]
    exact=json.loads((R/"revision_precision.json").read_text());motion=json.loads((R/"realized_motion.json").read_text());vis=json.loads((R/"visible_changes.json").read_text());rec=json.loads((R/"recovery/outcomes.json").read_text())
    audits=[r for p in sorted((R/"initial_audit").glob("*.json")) for r in json.loads(p.read_text())]
    ar={}
    for mode in ("nominal","offset_near","offset_far"):
        aa=[r for r in audits if r["mode"]==mode]
        ar[mode]=dict(n=len(aa),identical_reset=sum(r["reset_digest_matches"] for r in aa),
             requested_xy_error_mm_median=float(np.median([r["intended_xy_error_mm"] for r in aa])),
             non_target_position_delta_mm_max=max(r["other_max_mm"] for r in aa),robot_delta_max=max(r["robot_initial_delta"] for r in aa))
    sensory={k:json.loads((R/"sensory_split"/(k+".json")).read_text()) for k in ("newlayout","newtask")}
    out=dict(physical=phys,independent_resets=ar,recognition=re,tangent_retrieval=turns,three_seed_turns=ensemble,latency=lat,factorial_sensory_substitutions=sensory,within_condition_and_priors=strat,visible_changes=vis["summary"],causal_precision_check=exact,small_physical_changes=motion["small_motion"],realized_physical_excursions=motion["physical"],
             prospective_returns=rec["options"],prospective_budgets=rec["budgets"],live=rec["live"])
    out["sampling_units"]=dict(episodes=len(manifest),target_tape_groups=len({r["group"] for r in manifest}),native_instruction_init=len({(r["task_name"],r["init"]) for r in manifest}),instruction_names=len({r["task_name"] for r in manifest}),tape_target_phases=len({(r["case"],r["target_idx"]) for r in manifest}))
    out["relative_evidence"]={"complete_terminal_recovery":"recovery/outcomes.json","single_landmark_exact_null":"recovery/stratified_calls.json","two_landmark_exact_null":"recovery/timing_null.json","pose_free_tracker":"tracking/outcomes.json","bounded_contact_replication":"gentle/summary.json"}
    gentle=R/"gentle/summary.json"
    if gentle.is_file():
        g=json.loads(gentle.read_text());out["bounded_contact_replication"]={k:g[k] for k in ("n","groups","unique_native_starts","selection","physical","physical_checks")}
    savejson(R/"summary.json",out)
    roster={k:dict(conditions=sum(r["split"]==k for r in manifest),task_initializations=len({(r["task_name"],r["init"]) for r in manifest if r["split"]==k}),instructions=len({r["task_name"] for r in manifest if r["split"]==k}),tapes=len({r["case"] for r in manifest if r["split"]==k})) for k in ("train","validation","newlayout","newtask")}
    savejson(R/"roster_counts.json",roster)
    n=phys["all/all"];hidden=[v for v in data["pairs"] if v["mode"] in ("slick","slip")];nom=phys["all/nominal"]
    text=["# Can a robot tell whether it actually picked up the object?", "",
       f"The sampler executed {data['n']:,} native LIBERO trajectories with 28 successful source command tapes. The 718 target-phase/tape groups represent 274 distinct instruction and initialization pairs. Each group shares the instruction, initial-state identity, source-relative time and all seven applied commands. Named-object acquisition changed in **{n['opposite']} of {n['matched_nominal_pairs']}** nominal-versus-perturbed comparisons. Every command in every shared prefix was checked.",
       "", "An acquisition requires three consecutive native control ticks with bilateral contact on the intended object while it is at least 25 mm above its settled starting height. A closed gripper alone does not establish this endpoint. The nominal replay met it in "+str(nom["held"])+" / "+str(nom["n"])+" cases.",
       "",f"The invisible friction and post-contact force conditions preserved the original exterior-camera prefix in {sum(r['rgb_prefork_equal']==True for r in hidden)}/{len(hidden)} pairs and the wrist-camera prefix in {sum(r['wrist_prefork_equal']==True for r in hidden)}/{len(hidden)}. A true movement can subsequently change both the picture and the measured finger separation.",
       "","## Recognition on different initial layouts and instructions","",
       "The entries below are pair-ranking accuracy. Given identical applied motions, did the reader assign higher probability to the episode that acquired the intended object? Ties score one half. Three fits produce one averaged score per episode. Four instruction identities are fully held out. Layout generalization uses familiar task/tape identities at disjoint initial states.",
       "","| Observer | New layouts | Held-out instructions |","|---|---:|---:|"]
    for mode in SPECS:
        text.append("| "+mode+" | "+" | ".join(metric(re[s]["models"][mode]["events"]["decision"]["paired"]) for s in ("newlayout","newtask"))+" |")
    text.append("The deliberate horizontal force pulse can eject an object. At the registered decision, its median maximum lateral separation from nominal is "+f"{motion['physical']['newlayout/slip']['peak_xy_q'][1]:.0f} mm on familiar layouts and {motion['physical']['newtask/slip']['peak_xy_q'][1]:.0f} mm on unseen instructions. Pure friction changes give {motion['physical']['newlayout/slick']['peak_xy_q'][1]:.0f} and {motion['physical']['newtask/slick']['peak_xy_q'][1]:.0f} mm. The full cohort includes the severe stress, and the small-excursion and within-condition comparisons isolate ordinary-size changes.")
    for s in ("newlayout","newtask"):
        d=re[s];m=d["comparisons_to_prefix"]["causal_all"]["all"];a=d["improvement_for_earlier_token"];q=d["models"]["prefix_all"]["query"]
        text.extend(["",f"**{s}.** {d['n']} episodes span {d['distinct_tasks']} instructions, {roster[s]['task_initializations']} unique native task/initialization identities and {m['n']} informative nominal-versus-change pairs. The prefix mixer versus causal attention difference is {m['difference']*100:+.1f} points, task-cluster interval [{m['cluster95'][0]*100:.1f}, {m['cluster95'][1]*100:.1f}]. The same historical closure token moves from {fmt(a['second'])} to {fmt(a['first'])} after observing the lift."])
        itm=d["comparisons_to_prefix"]["prefix_state"]["arm5_finger1"]
        if itm:text.append(f"When wrist translation differs by <5 mm and finger positions by <1 mm at decision time, the full reader scores {fmt(itm['first'])} and the proprioception/command reader {fmt(itm['second'])} on {itm['n']} pairs.")
        same=sensory[s]["methods"]["prefix_all"]["all"]
        if same["natural"]:
            text.append(f"Replacing the entire measured robot history by the same nominal history in both executions leaves camera-only pair ranking at {fmt(same['vision_with_nominal_robot']['first'])}. Fixing both camera histories to nominal while varying the measured robot leaves {fmt(same['state_with_nominal_cameras']['first'])}. These are controlled input substitutions on {same['natural']['n']} fully time-aligned discordant pairs.")
        fine=motion["small_motion"][s]["prefix_all"]["all_max_25mm"]
        if fine:text.append(f"Restricting evaluation further to nominal/perturbed pairs in which the intended object's entire 3D path stayed within 25 mm until the decision leaves {fine['n']} discordant pairs. Full-reader ranking there is {fmt(fine['first'])}. The most severe synthetic condition applies a mass-scaled lateral force for five native controls and temporarily lowers friction; its realized excursions are archived separately.")
        bind=json.loads((R/"binding"/(s+".json")).read_text())
        if bind.get("interactions"):
            value=bind["methods"]["prefix_all"]["all"]
            text.append(f"Changing both the physical execution and the explicitly named query produced {bind['interactions']} informative query-by-scene contrasts across {bind['physical_groups']} native groups. Full-reader accuracy was {fmt(value['first'])}; {bind['genuine_identity_reversal']} pairs actually reversed which object was acquired. Prompt-independent scene confidence and scene-independent word bias both cancel in this contrast.")
        n_alt=q[0]["n"]
        if n_alt:text.append(f"Querying another real target from the same source tape gives {q[0]['informative']}/{n_alt} informative query pairs. Seed-11 correct target preference is {fmt(q[0]['actual_named_target_preference'])}.")
    text+=["","## What actually changes in the image and in the old token?","",
           "The following timing starts when the perturbation is applied during a genuinely matched motion. Both cameras can be pixel-identical until contact dynamics have had time to influence the next observation. Raw DINO distance is measured in all 13,056 coordinates per view. The source median adjacent two-tick movement supplies the reference scale; two successive above-scale observations are required for the reported visual onset."]
    for k in ("newlayout","newtask"):
        v=vis["summary"][k+"/both/opposite"];parts=[]
        for camera in ("exterior","wrist"):
            d=v["views"][camera]["first_typical_DINO_step_ms"]
            parts.append(f"{camera} {d['p10_p50_p90'][1]:.0f} ms ({d['n']}/{v['n']} pairs reached the scale)" if d["n"] else f"{camera} no threshold crossings")
        q=re[k]["models"]["prefix_all"]["full_dimensional"];rank=np.mean([x["revision_effective_rank"] for x in q]);latest=np.mean([x["latest_effective_rank"] for x in q])
        text.append(f"**{k}.** Median full-DINO change after a hidden intervention that flipped acquisition: "+", ".join(parts)+f". Across three fitted observers, the 128-coordinate latest token has effective rank {latest:.1f}, while the closure-token revision from close to decision has effective rank {rank:.1f}.")
        causal_max=max(x["max_coordinate"] for x in exact[k]["causal_all"].values());prefix_norm=float(np.mean([v["median_l2"] for v in exact[k]["prefix_all"].values()]))
        text.append(f"With identical tensor shapes and full-precision inference, allowing later observed frames changes at most {causal_max:.2g} in any causal closure-token coordinate. The prefix mixer shows a median full-vector displacement of {prefix_norm:.2f} across seeds. Mixed-precision changes close to zero can alter the ordering of tied scores.")
        vals=lat[k]["prefix_all"]
        ts=[m+" "+(str(vals[m]["first_sustained_ms"])+" ms" if vals[m]["first_sustained_ms"] is not None else "no sustained crossing") for m in ("slick","slip")]
        text.append("For the seed-11 full-prefix reader, the first three consecutive scoring times above 65% pair ranking with the task-cluster interval above chance were "+", ".join(ts)+". Source-event alignment and the limited number of task clusters constrain exact timing conclusions.")
    text+=["","## Does the observer learn more than the disturbance base rate?","",
        "A deliberate hidden perturbation does not determine the outcome, but it predicts acquisition frequency strongly. The following comparison grants a frequency-only baseline the true perturbation identity. Prevalences are fitted on source trials. For the stricter visual test, instruction, object query, command tape, perturbation and evaluation clock all stay fixed; success and failure must occur on different held-out physical initializations within the same stratum. Each eligible stratum counts equally.",
        "","| Predictor | New-layout paired rank at fixed condition | New-instruction paired rank at fixed condition |","|---|---:|---:|"]
    for model in ("condition_prevalence","instruction_condition","prefix_all","causal_all","prefix_state","prefix_vision","last_all","turn_raw","turn_causal_all_s11"):
        text.append("| "+model+" | "+" | ".join(metric(strat[k]["methods"][model]["within_condition"]["all"].get("equally_weighted_strata")) for k in ("newlayout","newtask"))+" |")
    for k in ("newlayout","newtask"):
        methods=strat[k]["methods"];v=methods["prefix_all"];b=methods["condition_prevalence"];t=v["within_condition"]["all"]
        text.append(f"**{k}.** Source-fit perturbation prevalence alone gives ordinary AUROC {fmt(b['ordinary_auc'])} and {fmt(b['matched_direction']['all']['first'])} matched nominal/perturbed ranking. Holding the disturbance type and motion tape fixed leaves {t['eligible_strata']}/{t['possible_strata']} informative strata and {t['n_pairs']} cross-layout contrasts. On matched nominal/perturbed trials, learned ranking is {metric(v['matched_direction']['hit_to_miss'])} on ordinary hit-to-miss changes and {metric(v['matched_direction']['miss_to_hit'])} on reverse miss-to-hit changes.")
    text+=["","## Do signed turns transfer across objects?","",
           "At each registered time, the descriptor is outgoing minus incoming unit tangent. The central lift spans four native ticks on either side, so it is available 200 ms after that landmark. The gallery excludes the query object family, task instruction and source tape. Each query searches its 96 nearest eligible source motion/timing contexts, followed by a five-neighbor signed-cosine vote. This experiment records acquisition evidence; it does not run a tokenizer or choose an action boundary.",
           "","| Representation (seed 11 where fitted) | New layouts | Held-out instructions |","|---|---:|---:|"]
    for ident in ("raw","proprio","commands","initial_causal_all_s11","shuffled_causal_all_s11","uniform_causal_all_s11","causal_all_s11","orthogonal_causal_all_s11","prefix_all_s11","orthogonal_prefix_all_s11"):
        text.append("| "+ident+" | "+" | ".join(fmt(turns[s][ident]["ref_lift_h4/turn/signed"].get("concordance")) for s in ("newlayout","newtask"))+" |")
    for split in ("newlayout","newtask"):
        x=ensemble[split]["causal_all"];e=x["ensemble"];change=x["paired_minus_camera_family"];per=", ".join(fmt(t) for t in x["per_seed"])
        text.append(f"**{split}.** Causal observer seeds 11, 22 and 33 score {per}. Averaging neighbor scores across the three independent fits gives {fmt(e['concordance'])} on {e['opposite_pairs']} opposite-outcome pairs. Paired difference to raw DINO is {change['difference']*100:+.1f} points, object-family cluster interval [{change['cluster95'][0]*100:.1f},{change['cluster95'][1]*100:.1f}]. The corresponding net-chord readout scores {fmt(x['chord']['concordance'])}.")
    text+=["","Independent observer fits used per-episode physical labels. They had no paired, geometric alignment or contrastive objective. Removing the learned four-channel readout subspace tests how much retrieval remains outside its trained outcome directions. A uniform within-group training-label permutation includes fixed points. A separate no-self derangement preserves group counts but can induce negative dependence on the original label. Full-dimensional chord, unsigned, within-group held-out-label permutation, model-seed and object-family results are in summary.json.",
           "","## Can recognition improve a real recovery?","",
           "The registered test contains 180 perturbation conditions on 36 native task/initialization layouts across nine tasks. Nominal, slick and slip begin from the same reset for a given task and initialization. For each state, four true simulation branches run to native success or timeout. Gates were frozen using 60 independent calibration states. A retry opens the gripper, retreats, locates the target from current RGB using one annotated same-instruction demonstration, and re-executes an aligned approach. This actuator has few-shot same-task reference access. Each task has five perturbation conditions at four unseen state IDs.",
           "","| Frozen allocation or baseline | Requested retries | Test goals | Familiar goals | Held-out instruction goals |","|---|---:|---:|---:|---:|"]
    for nm in ("always_carry","always_early","always_decision","always_late","prefix_all_decision_b50","causal_all_decision_b50","last_all_decision_b50","prefix_state_decision_b50","prefix_vision_decision_b50","prefix_all_observed_loss_b50","prefix_all_sequential_b50","calibrated_return_b50","hash_matched_prefix_calls","hash_matched_sequential_times","privileged_condition_return_budget"):
        z=rec["budgets"];text.append(f"| {nm} | {z['all'][nm]['requested']}/180 | {z['all'][nm]['goal']}/180 | {z['familiar'][nm]['goal']}/{z['familiar'][nm]['n']} | {z['heldout_instruction'][nm]['goal']}/{z['heldout_instruction'][nm]['n']} |")
    seq=rec["contrasts"]["all"]["prefix_all_sequential_b50"]["hash_matched_sequential_times"]["goal"]
    text+=["",f"The sequential two-opportunity reader gains {seq['wins']} and loses {seq['losses']} goals relative to shuffling its early/decision/carry choices inside each identical task and initialization. This control preserves exactly how many calls occur at each time. The privileged-condition row grants an additional diagnostic access to the hidden disturbance ID and source-calibrated intervention benefit, with the same calls per group as the primary reader."]
    a=rec["contrasts"]["all"]["prefix_all_decision_b50"]["hash_matched_prefix_calls"]["goal"];l=rec["live"]
    text+=["",f"Compared with an equal-count allocation in the same task/initialization group, the primary learned gate gains {a['wins']} unique successes and loses {a['losses']}. Net difference {a['difference']*100:+.1f} points, task-cluster interval [{a['task_cluster_ci95'][0]*100:.1f}, {a['task_cluster_ci95'][1]*100:.1f}].",
           "",f"The main count recombines prospectively selected, physically executed branches. Separately, **{sum(v['actual_goal'] for v in l)}/{len(l)}** independent native episodes ran the trained observer in real time. {sum(v['actual']==v['intended'] for v in l)}/{len(l)} gated decisions agreed with the frozen selection, and {sum(v['same_applied_commands'] for v in l)}/{len(l)} produced identical full command sequences.",
           "","## Evidence and scope","",
           "- [Interactive synchronized camera reader](reader/index.html)",
           "- [Cross-object turn atlas with both cameras](atlas/index.html)",
           "- [Complete statistical results](summary.json)",
           "- [Native branch outcomes, counterfactual contrasts and replay parity](recovery/outcomes.json)",
           "- [All physical pair records and passive labels](physics_inventory.json)",
           "- [Frozen source and test roster](manifest.jsonl)",
           "","The primary recognition bank observes a source-centered grasp window. The classifier receives the task instruction and named target query. Two RGB streams arrive at 10 Hz and native control/labels at 20 Hz. Hidden geometry stays on the evaluator side. Four new instructions and nine recovery tasks support a scoped simulation claim. Per-seed, initial-layout and per-task evidence is retained; repeated perturbations from the same physical scene are dependent."]
    trak=json.loads((R/"tracking/outcomes.json").read_text())
    f=json.loads((R/"tracking/fit.json").read_text())
    text+=["","## Correcting visual reacquisition after occlusion","",
          "A calibration case exposed a failure of single-image re-localization after opening the gripper. This separate study trained one softmax mixture across reset, before-opening and after-opening views. The registered localization pool includes 360 training trials and 120 source-validation trials across six tasks; a trial terminating before the re-observation contributes no invented localization target. Deployed estimation used the source visual reference, current camera and robot measurements. Nine instructions, two fresh native starts and five physical variants give 90 new cases.",
          "","| Correction after the same opportunity | Validation mean XY error | Native goals if always called | Goals under the same frozen recognition gate |","|---|---:|---:|---:|"]
    for mode in ("current","initial","bounded","learned"):
        allc=trak["policies"]["all"]
        text.append(f"| {mode} | {f['validation_methods'][mode]['mean_mm']:.1f} mm | {allc['always_'+mode]['goals']}/90 | {allc['prefix_all_'+mode]['goals']}/90 |")
    scale=json.loads((R/"tracking/localization_scale.json").read_text())["validation"]
    inside=scale["within_180mm"];allv=scale["all"]
    text.append(f"Validation median XY error is {allv['methods']['current']['median_mm']:.1f} mm from the current view and {allv['methods']['learned']['median_mm']:.1f} mm with learned reference memory. The actuator clamps corrections at 180 mm; {allv['n']-inside['n']}/{allv['n']} validation targets exceeded that source-relative range and {allv['beyond_1m']} moved over a metre. Within the reachable displacement range, mean error is {inside['methods']['current']['mean_mm']:.1f} mm versus {inside['methods']['learned']['mean_mm']:.1f} mm. Across prospective scenarios excluding the artificial horizontal force pulse, current-only and learned correction solve {trak['policies']['no_force_pulse']['always_current']['goals']} and {trak['policies']['no_force_pulse']['always_learned']['goals']} of {trak['policies']['no_force_pulse']['always_current']['n']} under the identical compulsory retry.")
    e=trak["paired"]["all"]["always_learned"]["always_current"]["goal"];li=trak["live"]
    text+=["",f"At identical open/retreat/approach timing and action budget, the learned actuator gained {e['wins']} goals and lost {e['losses']} versus the current image alone. Paired effect {e['difference']*100:+.1f} points, task-cluster interval [{e['task_cluster_ci95'][0]*100:.1f},{e['task_cluster_ci95'][1]*100:.1f}]. The independent fully online gate and learned actuator solved {sum(v['goal'] for v in li)}/{len(li)}, with {sum(v['same_commands'] for v in li)}/{len(li)} full action arrays matching the sealed selected branch.",
           "", "[Inspect actual outcome-changing and unchanged rollouts](control_reader/index.html) · [All actuator and gate contrasts](tracking/outcomes.json)"]
    fixed=rec["budgets"]["all"];seq=rec["contrasts"]["all"]["prefix_all_sequential_b50"]["hash_matched_sequential_times"]["goal"]
    text.extend(["","### Early retry changes the control comparison","",
                f"At the single lift landmark, the observed-prefix gate solves {fixed['prefix_all_decision_b50']['goal']}/180 with {fixed['prefix_all_decision_b50']['executed']} calls, the exact hashed allocation solves {fixed['hash_matched_prefix_calls']['goal']} and a source-fitted privileged disturbance prior solves {fixed['privileged_condition_return_budget']['goal']}. The latest-frame gate solves {fixed['last_all_decision_b50']['goal']} with {fixed['last_all_decision_b50']['executed']} calls. Allowing either an early or a lift retry changes the score to {seq['a']} versus {seq['b']} for the hash allocation with exactly the same early, lift and unused calls at every start. The paired interval spans {100*seq['task_cluster_ci95'][0]:.1f} to {100*seq['task_cluster_ci95'][1]:+.1f} points. Always retrying early solves {fixed['always_early']['goal']}/180, using all 180 calls. A state-only early gate solves {fixed['prefix_state_early_b50']['goal']} with {fixed['prefix_state_early_b50']['executed']} calls. The single-landmark advantage and evidence for multi-time scheduling should be interpreted separately. [Full within-start and within-condition timing distributions](recovery/timing_null.json)"])
    condition_file=R/"recovery/stratified_calls.json"
    if condition_file.is_file():
        ctrl=json.loads(condition_file.read_text())["policies"]["prefix_all_decision_b50"]
        a,b,c=ctrl["all"],ctrl["exclude_severe_pulse"],ctrl["heldout_instruction"]
        text.extend(["","## Does identifying the disruption explain the gain?","",
            f"The frozen gate solves {a['goals']}/{a['n']}. Randomly assigning exactly the same number of calls within each instruction and physical intervention gives {a['exact_expected_goals_at_identical_cell_budgets']:.2f} expected goals. Each of the {a['strata']} cells contains four new native starts. The exact conditional randomization tail is {a['exact_null_tail_probability_ge_observed']:.2g}. Removing the severe horizontal force leaves {b['goals']}/{b['n']} versus {b['exact_expected_goals_at_identical_cell_budgets']:.2f} expected. Withheld instructions alone give {c['goals']}/{c['n']} versus {c['exact_expected_goals_at_identical_cell_budgets']:.2f} expected. This is a sensitivity analysis of already sealed native outcomes. [Every allocation and grouped interval](recovery/stratified_calls.json)"])
    text.extend(["","## Bounded physical replication","",
           "A second protocol selects weaker contact changes on familiar source starts, then sends every unchanged and changed pair from seven fresh layouts through the frozen observers. The separate acquisition and pre-opening retention landmarks use the original dual cameras and measured robot state. [Physical effects, full denominators and actual camera pairs](gentle/index.html)."])
    (R/"summary.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":main()
