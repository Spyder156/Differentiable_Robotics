"""Build the offline study page from verified held CSVs and the frozen registry."""
import argparse
import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path

from benchmark.score import held_cases, paired, plot, read_runs, resources, summarize


LABELS = {"native":"Native policy", "native_return":"Fixed chunks + episode outcome",
          "geometry_return":"Motion chunks + episode outcome"}


def table(head, rows):
    cells = lambda v: html.escape(str(v))
    return ("<div class=scroll><table><thead><tr>"+"".join(f"<th>{cells(k)}</th>" for k in head)
            +"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{cells(k)}</td>" for k in row)
            +"</tr>" for row in rows)+"</tbody></table></div>")


def write(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def measured_imitation(root, row):
    arm, step = row["arm"], row["step"]
    if row["family"].lower()=="act":
        path = root/"act/models"/f"{arm}_{step}.json"
        field = "train_gpu_seconds"
    elif row["family"].lower() in ("pi05","pi0.5","π0.5"):
        path = root/"pi/outputs"/arm/f"step{step:06d}"/"receipt.json"
        field = "supervised_gpu_seconds"
    else:
        return
    if path.is_file() and row["seed"]==11:
        data = json.loads(path.read_text())
        if int(data["step"])!=step or data["arm"]!=arm:
            raise ValueError(f"Checkpoint identity mismatch for cost at {path}")
        row["imitation_gpu_hours"] = float(data[field])/3600


def source_training(root):
    rows=[]
    f=root/"act/results.json"
    if f.is_file():
        for key, r in json.loads(f.read_text()).get("native_return_source",{}).items():
            step,arm=key.split("_",1)
            rows.append(("ACT",arm,int(step),r["solves"],r["episodes"],r["actual_chunks"]))
    f=root/"pi/source_returns.csv"
    if f.is_file():
        grouped={}
        with f.open(newline="") as stream:
            for r in csv.DictReader(stream):
                arm,step=r["arm"],int(r["step"])
                if arm not in LABELS:
                    continue
                g=grouped.setdefault((arm,step),[0,0,0])
                g[0]+=int(r["success"]);g[1]+=1;g[2]+=int(r["plans"])
        rows.extend(("π0.5",arm,step,*v) for (arm,step),v in grouped.items())
    return sorted(rows,key=lambda r:(r[0],r[2],tuple(LABELS).index(r[1])))


def checkpoint_summary(complete, effects):
    summaries=[]
    families=sorted({row["family"] for row in complete})
    for family in families:
        panels={}
        for row in complete:
            if row["family"]==family and row["seed"]==11:
                panels.setdefault(row["step"],{})[row["arm"]]=row["solves"]
        ready=[step for step,arms in panels.items() if set(arms)==set(LABELS)]
        if not ready:
            continue
        step=max(ready)
        v=panels[step]
        difference=next(r for r in effects if r["family"]==family and r["seed"]==11 and r["step"]==step
                        and r["arm"]=="geometry_return" and r["reference"]=="native_return")
        effect=difference["difference_pp"]
        shade, description=("#42695a","more solves") if effect>0 else ("#963f38","fewer solves") if effect<0 else ("#856521","same solve count")
        title=family.upper() if family.lower()=="act" else "π0.5"
        summaries.append(f'<section style="border-left:4px solid {shade};padding-left:1em"><strong>{title} · {step:,} demonstration updates · {description} with motion chunks</strong><br>'
                         f'Motion chunks solved <b>{v["geometry_return"]}/80</b>, fixed chunks with the same outcome loss solved <b>{v["native_return"]}/80</b>, and the native policy solved <b>{v["native"]}/80</b>. '
                         f'On the matched outcome-loss comparison, motion chunks gained {difference["new_solves"]} starts and lost {difference["lost_solves"]}.</section>')
    return "".join(summaries)


def secondary_summary(root):
    act=root/"act"
    rows=[]
    for study in ("wide","followup","warm","intermediate_timing","action_credit"):
        sub=act/study
        if not (sub/"verified.json").is_file() or not (sub/"scores.json").is_file():
            continue
        stats=json.loads((sub/"scores.json").read_text())
        if study=="wide":
            for ref in ("geometry_return","native_return"):
                e=stats["wide_vs"][ref]
                rows.append(["Full-queue geometry",LABELS[ref],"25 / 49",stats["methods"]["geometry_wide"]["solves"],
                             stats["methods"][ref]["solves"],e["wins"],e["losses"]])
        elif study=="followup" and stats.get("selected")=="seed22":
            v=stats["success"]
            with (sub/"held.csv").open(newline="") as stream:
                pairs={}
                for case in csv.DictReader(stream):
                    pairs.setdefault(case["case_id"],{})[case["arm"]]=int(case["success"])
            assert len(pairs)==80 and all(set(p)==set(LABELS) for p in pairs.values())
            for ref in ("native_return","native"):
                differences=[p["geometry_return"]-p[ref] for p in pairs.values()]
                rows.append(["Motion chunks, second training seed",LABELS[ref],"17 / 43",v["geometry_return"],
                             v[ref],differences.count(1),differences.count(-1)])
        elif study=="intermediate_timing":
            rows.append(["Learned timing at 10k","Same weights, fixed ten","17 / 43",stats["adaptive"],
                         stats["fixed10"],stats["wins"],stats["losses"]])
        elif study=="warm":
            for arm,v in stats["whole_task"].items():
                rows.append([LABELS[arm]+" with later outcome training","Same arm, original schedule",
                             "28 / 44",v["warm"],v["original"],v["wins"],v["losses"]])
        elif study=="action_credit":
            for ref,description in (("geometry_detached","Same actor, boundary gradient blocked"),
                                    ("fixed_return","Equally continued fixed ACT"),
                                    ("geometry_joint_fixed10","Same actor, fixed ten")):
                e=stats["joint_vs"][ref]
                rows.append(["Turns trained on executed commands",description,"8 / 46",stats["held"]["geometry_joint"]["solves"],
                             stats["held"][ref]["solves"],e["wins"],e["losses"]])
    if not rows:
        return ""
    return ("<h2>Which changes helped on complete ACT trials?</h2><p>Each comparison uses both policies on the same 80 official starts. The layout column identifies the two placements per instruction.</p>"+
            table(["Policy","Reference","Layouts","Solved /80","Reference /80","Gains","Losses"],rows))


def build_archived(root, path, receipt_paths):
    cases = held_cases(root / "registry")
    runs = read_runs(receipt_paths, cases)
    rows = summarize(runs, cases)
    costs = resources(receipt_paths)
    for r in rows:
        r.update(costs[r["family"], r["arm"], r["seed"], r["step"]])
        measured_imitation(root,r)
    effects = paired(runs, cases)
    path.mkdir(parents=True, exist_ok=True)
    write(path/"results.json", json.dumps(dict(checkpoints=rows,comparisons=effects),indent=2)+"\n")
    complete = [r for r in rows if r["complete"]]
    now = datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")
    text = ["""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Motion chunks | LIBERO benchmark</title>
<style>*{box-sizing:border-box}body{background:#f5f4ef;color:#162722;font:16px/1.5 system-ui,sans-serif;margin:auto;max-width:1080px;padding:4vw}h1{font-size:clamp(30px,5vw,58px);line-height:1.03;max-width:22ch;margin:.4em 0}h2{margin:2em 0 .5em;font-size:23px}p{max-width:82ch}.scroll{overflow-x:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}th,td{padding:8px 11px;text-align:left;border-bottom:1px solid #d5dcd7}th{color:#23423b;font-size:.85em}small,footer{color:#4d6159}a{color:#006957}img{max-width:100%;display:block}.note{border-left:4px solid #b97b22;padding-left:1em}section{margin:1em 0}dt{font-weight:bold}dd{margin:0 0 .6em}code{font-size:.9em}</style>
<header><small>LIBERO · FROM RANDOM INITIALIZATION</small><h1>Can learned motion geometry improve task completion?</h1></header>
<p>The robot encodes its camera views, gripper state and goal over time. A turn in the enriched representation can change when it issues its next sequence of commands. Within each policy family, the original action decoder produces every movement.</p>
<h2>What the experiment changes</h2><dl><dt>Native policy</dt><dd>Learn ordered commands from demonstrations. Execute on a fixed schedule.</dd>
<dt>Fixed chunks + episode outcome</dt><dd>Keep the fixed schedule. Learn from the final success or failure of the robot’s own attempts.</dd>
<dt>Motion chunks + episode outcome</dt><dd>Learn a full-width temporal representation. Use its signed changes to time decisions. Every issued chunk shares the same episode outcome coefficient, however long that chunk lasted.</dd></dl>
<p>Each checkpoint faces all 40 instructions on two registered starting layouts. A solve means the robot satisfied the full instruction in the simulator. The two layouts were held out of outcome training. These instructions are represented in the demonstrations.</p>"""]
    latest=checkpoint_summary(complete,effects)
    if latest:
        text.append("<h2>Latest complete comparisons</h2>"+latest)
    text.append(f"<h2>Completed tasks</h2><p>{sum(r['evaluated'] for r in rows)} held rollout receipts · {len(complete)} complete checkpoint panels · updated {now}.</p>")
    if rows:
        entries=[]
        for r in rows:
            suites = [f"{r['suites'][s]['solves']}/{r['suites'][s]['evaluated']}" if s in r['suites'] else "—"
                      for s in ("spatial","object","goal","10")]
            entries.append([r["family"],LABELS[r["arm"]],r["seed"],r["step"],
                            f"{r['solves']}/{r['evaluated']}" + ("" if r["complete"] else " in progress"),
                            r["tasks_solved_on_both_starts"] if r["complete"] else "—",*suites,
                            round(r["plans_per_100_controls"],2) if "plans_per_100_controls" in r else "—"])
        text.append(table(["Family","Policy","Seed","Updates","Rollouts solved","Tasks solved twice /40",
                           "Spatial","Object","Goal","Long","Plans /100 controls"],entries))
        from benchmark.episode import build as replays
        replays(root,receipt_paths)
        if (path/"episode.html").is_file():
            text.append('<p><a href="episode.html">Replay the three policies on the same bowl task</a></p>')
        if (path/"contrasts.html").is_file():
            text.append('<p><a href="contrasts.html">Replay matched starts where geometry gains or loses a solve</a></p>')
        from benchmark.geometry_catalog import update as update_geometry
        update_geometry(root)
        if (path/"geometry.html").is_file():
            text.append('<p><a href="geometry.html">Rotate and scrub the actual learned state and signed turn alongside both cameras</a></p>')
        projection=root/"pi/benchmark/geometry_projection"
        if (projection/"verified.json").is_file() and (projection/"index.html").is_file():
            text.append('<p><a href="../pi/benchmark/geometry_projection/index.html">See π0.5’s states and signed turns on axes fitted to separate training starts</a></p>')
    else:
        text.append("<p class=note>Waiting for the first verified held rollout.</p>")
    if complete:
        plot(complete,path/"success.png")
        text.append('<img src="success.png" alt="Observed success at each complete checkpoint">')
        if any("training_gpu_hours" in r for r in complete):
            plot(complete,path/"success_by_gpu_hour.png",axis="training_gpu_hours")
            text.append('<img src="success_by_gpu_hour.png" alt="Success versus cumulative training GPU hours">')
        elif any("imitation_gpu_hours" in r for r in complete):
            plot(complete,path/"success_by_imitation_gpu_hour.png",axis="imitation_gpu_hours")
            text.append('<img src="success_by_imitation_gpu_hour.png" alt="Success versus measured demonstration-training GPU hours"><p>Demonstration training time excludes collecting robot experience, terminal updates, compilation and evaluation.</p>')
    if effects:
        text.append("<h2>Changes on matched starts</h2><p>Gains count starts solved only by the first policy. Losses count the reverse. The interval resamples instructions, keeping each pair of starts together. Each row is one training seed.</p>")
        text.append(table(["Family","Policy","Reference","Seed","Updates","Gains","Losses","Change (pp)","95% task interval (pp)"],
                           ([r["family"],LABELS[r["arm"]],LABELS[r["reference"]],r["seed"],r["step"],
                             r["new_solves"],r["lost_solves"],round(r["difference_pp"],2),
                             " to ".join(f"{v:.1f}" for v in r["task_bootstrap_interval_pp"])
                             if r["between_task_variation"] else ("Zero discordant starts" if r["paired_discordances"]==0
                                                                   else "Constant in this sample")] for r in effects)))
        if any(not r["between_task_variation"] for r in effects):
            text.append("<p>With identical differences for all forty tasks, resampling produces the same number every time. This panel cannot establish equivalence or bound the gap on future starts.</p>")
    text.append(secondary_summary(root))
    source=source_training(root)
    if source:
        text.append("<h2>What signal did the robot actually train on?</h2><p>These starts were set aside for collecting experience. A failed attempt supplies a negative coefficient to each chunk it issued. A group with only failures exercises that update but gives no observed example of a successful alternative. Ordinary ACT records these visits and discards their returns.</p>")
        text.append(table(["Family","Policy","Imitation updates","Source solves","Source attempts","Chunks issued"],
                          ([family,LABELS[arm],step,wins,n,k] for family,arm,step,wins,n,k in source)))
        if (path/"act_source_credit_10000.png").is_file():
            text.append('<img src="act_source_credit_10000.png" alt="Two real training attempts with an equal signed coefficient on every issued chunk"><p>Each bar spans one actual chunk. Its area is one unit of coefficient magnitude. Its height shows how that unit would divide across the commands it covers. The optimizer scores the joint action and timing of the chunk. Its actual gradient also depends on the action and the timing probabilities. The two examples are the first successful and first failed spatial task in case order at 10,000 updates.</p>')
    if (root/"act_checks/gradient.json").is_file():
        data=json.loads((root/"act_checks/gradient.json").read_text())
        detached,joint=(data["arms"][name] for name in ("geometry_detached","geometry_joint"))
        if detached["first_forward"]!=joint["first_forward"] or not detached["clock_grad"]==0<joint["clock_grad"]:
            raise ValueError("Incorrect ordered-command gradient control")
        text.append(f'<h2>Can demonstrated commands train the cut directly?</h2><p>Two identical ACT models predicted all 20 expert commands using two candidate cut times. On a local check with two real demonstration windows, both had exactly the same forward results. Allowing the sequence error to train the cut changed its reference-layer gradient from zero to {joint["clock_grad"]:.5f}. This verifies the training path. Its separate test of robot success uses layouts 8 and 46. <a href="../act_checks/gradient.json">Real input and gradient receipt</a></p>')
    for diagnostic in sorted((root/"act/profiles").glob("issued_refresh_*.json")):
        q=json.loads(diagnostic.read_text())
        text.append(f"<h2>What did the {q['step']:,}-update ACT policies do differently?</h2><p>For each matched start, compare both policies up to the first one’s terminal time. The previous plan and the new plan both specify a command for the replanning tick. Their difference measures how much a refresh actually changed the command. Expert error is measured on the same 160 validation demonstrations.</p>")
        overview=[]
        for arm in ("native_return","geometry_return"):
            physical=q["rollout_case_means"][arm]
            expert=q["source_validation"][arm]
            overview.append([LABELS[arm],f"{expert['first10_arm']:.4f}",f"{100*physical['late_command_fraction']:.1f}%",
                             f"{physical['arm_refresh_change']:.3f}",f"{100*physical['jaw_reversal_fraction']:.1f}%"])
        text.append(table(["Policy","First-ten arm error","Commands from queue index 11 or later (1-based)",
                           "Mean arm change on refresh","Refreshes reversing jaw command"],overview))
    neutral=root/"act/neutral_clock"
    if (neutral/"verified.json").is_file():
        stats=json.loads((neutral/"scores.json").read_text())
        text.append("<h2>Does the learned turn add information beyond random timing?</h2><p>Both policies use the same final ACT weights and can issue six plans in 60 controls. On 80 fresh starts, one also uses the learned turn when choosing a boundary. The other draws each boundary using only the remaining time and plan budget.</p>")
        text.append(table(["Opening rule","Solved /80","Plans /100 controls"],
                          ([label,stats[key]["solves"],round(stats[key]["calls_per100"],2)] for key,label in (("learned","Learned turn"),("neutral","Random within the same budget")))))
        text.append(f'<p>The learned turn gained {stats["learned_only"]} solves and lost {stats["neutral_only"]} on paired starts. <a href="../act/neutral_clock/paired.csv">Inspect all 80 pairs</a></p>')
    rollin=root/"pi/extension/source_bank_end.json"
    if rollin.is_file():
        seen=json.loads(rollin.read_text())["records"]
        conditions=[]
        for remaining in sorted({r["remaining"] for r in seen}):
            selected=[r for r in seen if r["remaining"]==remaining]
            conditions.append((remaining,len(selected),sum(r["teacher"]["success"] for r in selected),
                               sum(r["hold"]["success"] for r in selected)))
        text.append("<h2>Can terminal feedback distinguish actions near the goal?</h2><p>In this source-only diagnostic, both futures start from the same verified physical state. One executes the recorded successful suffix. The other holds the arm still with the previous gripper command. The simulator grades the full task in both futures. The controls test whether the learner could encounter a meaningful difference in return from these starts.</p>")
        text.append(table(["Recorded controls left","Matched starts","Successful suffix solves","Hold solves"],conditions))
    volume=root/"act/volume"
    if (volume/"verified.json").is_file() and json.loads((volume/"verified.json").read_text())["status"]=="complete":
        stats=json.loads((volume/"scores.json").read_text())
        text.append("<h2>What happens when terminal training gets more experience?</h2><p>The full 40,000-update ACT executors are frozen. Both policies keep their original episode loss and gain either 160 or 1,280 more attempts with identical source starts. Every checkpoint faces the same 80 additional starts at layouts 6 and 38.</p>")
        text.append('<img src="../act/volume/success_by_episodes.png" alt="Measured task success versus number of on-policy robot attempts">')
        text.append(table(["Policy","Additional source attempts","Held solves /80"],
                          ([LABELS[arm],dose,stats["held"][f"{arm}_{dose}"]["solves"]]
                           for dose in (0,160,1280) for arm in ("native_return","geometry_return"))))
    diag = root/"diagnostics/historical_contact.json"
    if diag.exists():
        s = json.loads(diag.read_text())["summary"]
        text.append(f"<h2>Did earlier cuts already emphasize grasp commands?</h2><p>Across {s['executions']} earlier executions, there were {s['events']} measurable first sustained target grasps before the last incomplete block. Equal weight per chunk put <b>{s['mean_actual']:.2f}×</b> the uniform per-command weight on those controls. Swapping in a cut from another block of the same episode gave <b>{s['mean_shuffled']:.2f}×</b>. This checks where credit would fall in the older model. The new training experiment tests whether terminal feedback changes that allocation.</p>")
        if (path/"historical_grasp.png").exists():
            text.append('<img src="historical_grasp.png" alt="Recorded external and wrist views from the execution with median grasp weight, its active chunk, and grasp weights across the historical sample">')
    if (root/"act/index.html").is_file():
        text.append('<p><a href="../act/index.html">ACT compute, intervention scores and model receipts</a></p>')
    text.append('<footer><a href="results.json">Numeric checkpoint results</a> · <a href="../registry/registration.json">Frozen registry</a></footer></html>')
    write(path/"archived_three_arm.html","".join(text))


def build(root, path, receipt_paths):
    """Publish ordinary training curves as paper references; preserve the earlier diagnostic record."""
    cases=held_cases(root/"registry")
    all_runs=read_runs(receipt_paths,cases)
    stock={key:value for key,value in all_runs.items() if key[1]=="native"}
    rows=summarize(stock,cases)
    path.mkdir(parents=True,exist_ok=True)
    dst=path/"index.html"
    archived=path/"archived_three_arm.html"
    if dst.is_file() and not archived.is_file() and "Can learned motion geometry" in dst.read_text():
        write(archived,dst.read_text())
    entries=[]
    complete=[]
    for r in rows:
        name="ACT" if r["family"].lower()=="act" else "π0.5"
        if r["complete"]:
            complete.append(r)
        entries.append([name,r["step"],"Complete" if r["complete"] else "In progress",
                        f'{r["solves"]}/{r["evaluated"]}',r["tasks_solved_on_both_starts"] if r["complete"] else "—"])
    write(path/"ordinary_baselines.json",json.dumps(rows,indent=2)+"\n")
    page=['<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>LIBERO paper comparison</title><style>body{max-width:900px;margin:4vw auto;padding:1rem;color:#18342c;background:#f6f5ee;font:17px/1.5 system-ui}h1{line-height:1.12}table{border-collapse:collapse;background:white}th,td{text-align:left;border-bottom:1px solid #d4ddd6;padding:.5em .85em}img{width:100%}a{color:#165b48}</style><h1>LIBERO paper comparison</h1><p>Our research policy learns motion-based chunks from task-conditioned observations and episode outcomes. Its next experiment is paused for discussion.</p><h2>Ordinary baseline training</h2><p>ACT uses its standard imitation objective. π0.5 uses its standard flow objective. Both start from random weights. Each completed checkpoint faces all 40 instructions on the same two official starts per instruction.</p>',
          table(["Policy","Training updates","Panel","Rollouts solved","Instructions solved twice /40"],entries)]
    if complete:
        plot(complete,path/"ordinary_baselines.png")
        page.append('<p><img src="ordinary_baselines.png" alt="Ordinary policy task success at measured checkpoints"></p>')
    page.append('<p><a href="ordinary_baselines.json">Baseline scores</a></p>')
    if archived.is_file():
        page.append('<p><a href="archived_three_arm.html">Earlier modified-policy experiments</a></p>')
    write(dst,"".join(page)+"</html>")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--receipts",type=Path,nargs="*")
    a=p.parse_args()
    sources=a.receipts if a.receipts is not None else [x for x in (a.root/"act/held.csv",a.root/"pi/held.csv") if x.is_file()]
    build(a.root,a.root/"report",sources)
