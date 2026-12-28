"""Post-hoc CPU audit of task progression in three immutable native archives.

Use --archive for the project HDD root and --out for the new report directory.
The unit for comparing policies is a matched instruction, initialization and fit.
The closure rules below are specified independently of the object-contact labels.
"""
import argparse
import csv
import hashlib
from html import escape
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ARMS = ("full_geometry", "full_direct", "full_fixed", "parent_prior")
GROUPS = ("familiar", "long", "new")
METRICS = ("goal", "timeout", "any_new", "placed", "close140", "closed", "closed_measured",
           "held_proxy", "held_proxy12", "held_proxy24", "low_gap", "lift_proxy")
GAP_MIN = 0.018
OCCUPANCY_DELAY = 12


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def encode(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def any_run(mask, steps):
    return any(end - start >= steps for start, end in runs(mask))


def motion(q, action):
    # q[t] precedes the control at t; q[t+1] measures that control. The archive
    # contains the terminal image but not terminal q, so drop only the last control.
    assert q.shape == (len(action), 8) and action.shape[1] == 7
    gap = abs(q[1:, 6] - q[1:, 7])
    z = q[1:, 2]
    close = action[:-1, 6] > 0.5
    result = dict(held_proxy=False, held_proxy12=False, held_proxy24=False,
                  lift_proxy=False, low_gap=False, closed_measured=False)
    first_close = None
    for start, end in runs(close):
        if end - start < 5:
            continue
        if first_close is None:
            first_close = int(start)
        result["closed_measured"] |= any_run(gap[start:end] < 0.045, 5)
        settled = start + OCCUPANCY_DELAY
        if settled >= end:
            continue
        g = gap[settled:end]
        for label, threshold in (("held_proxy12", 0.012), ("held_proxy", GAP_MIN), ("held_proxy24", 0.024)):
            result[label] |= any_run(g >= threshold, 5)
        result["low_gap"] |= any_run(g <= 0.008, 5)
        result["lift_proxy"] |= any_run((g >= GAP_MIN) & (z[settled:end] - q[start, 2] >= .025), 5)
    result.update(first_close=first_close, closed=first_close is not None,
                  close140=first_close is not None and first_close+5 <= 140,
                  elapsed=len(action), close_fraction=float(close.mean()),
                  hand_path_m=float(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).sum()))
    return result


def tally(rows, metrics=METRICS):
    return {"n": len(rows), **{key: sum(int(r[key]) for r in rows) for key in metrics}}


def summary_by(rows, fields, metrics=METRICS):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(row[f]) for f in fields)].append(row)
    return {"/".join(group): tally(values, metrics) for group, values in sorted(groups.items())}


def select_rows(root):
    seen = set()
    rows = []
    full = read(root / "trial_table.json")
    for record in full:
        if record["controller"] not in ARMS:
            continue
        key = record["file"]
        p = root / "test" / key
        assert key not in seen
        seen.add(key)
        with np.load(p, allow_pickle=False) as f:
            state = f["goal_history"]
            clauses = json.loads(str(f["goal_clauses"]))
            assert len(state) == int(f["steps"])+1 and state.shape[1] == len(clauses)
            attained = (~state[0]) & state.any(0)
            hit = np.flatnonzero((state & ~state[0]).any(1))
            elapsed = int(f["steps"])
            assert bool(f["success"]) == bool(state[-1].all())
            family = str(f["family"])
            group = {"seen":"familiar", "omitted":"familiar", "withheld10":"long", "unseen90":"new"}[family]
            assert int(f["task"]) == record["task"] and str(f["suite"]) == record["suite"]
            rows.append(dict(file=key, arm=record["controller"], group=group, instruction=str(f["instruction"]),
                             suite=str(f["suite"]), task=int(f["task"]), init=int(f["init"]), seed=int(f["seed"]),
                             stress=str(f["stress"]), reset=str(f["start"]), camera=str(f["camera"]),
                             clauses=len(clauses), initial_true=int(state[0].sum()),
                             new_clauses=int(attained.sum()), initially_false=int((~state[0]).sum()),
                             any_new=bool(attained.any()), new_by140=bool(len(hit) and hit[0]<=140),
                             first_clause=int(hit[0]) if len(hit) else None,
                             placed=any(bool(ok) and c[0] in ("on","in") for ok,c in zip(attained,clauses)),
                             place_task=any(c[0] in ("on","in") for c in clauses),
                             clause_names="|".join(c[0]+":"+c[1] for ok,c in zip(attained,clauses) if ok),
                             timeout=not bool(f["success"]) and elapsed==int(f["horizon"]), horizon=int(f["horizon"]),
                             goal=bool(f["success"]), **motion(f["q"],f["applied"])))
    assert len(rows)==18*2*3*2*4
    return rows


def paired(rows):
    cells=defaultdict(dict)
    for r in rows:
        cells[(r["suite"],r["task"],r["init"],r["seed"],r["stress"])][r["arm"]]=r
    groups=defaultdict(list)
    fingerprint_disagreements=0
    for key,cell in cells.items():
        assert len(cell)==len(ARMS)
        fingerprints={(v["reset"],v["camera"]) for v in cell.values()}
        fingerprint_disagreements+=len(fingerprints)!=1
        a,b=cell["full_geometry"],cell["full_fixed"]
        for metric in ("closed","held_proxy","lift_proxy","any_new","goal"):
            groups[(a["group"],a["stress"],metric)].append(int(a[metric])-int(b[metric]))
    assert fingerprint_disagreements==0
    return {"matched_starts":len(cells),"fingerprint_conflicts":fingerprint_disagreements,
            "geometry_vs_fixed":{"/".join(k):dict(n=len(lst),gain=lst.count(1),loss=lst.count(-1))
                                for k,lst in groups.items()}}


def independent_labels(root):
    records=[]
    for p in sorted((root/"diagnostics").glob("*.json")):
        d=read(p)
        assert all(d[k] for k in ("verified","reset","initial_camera","states","terminal_camera"))
        with np.load(root/"native"/d["source"],allow_pickle=False) as f:
            m=motion(f["q"],f["applied"])
        for label,name,condition in (("any_grasp","first_grasp",False),("target_grasp","first_grasp",True),
                                     ("target_lift","first_held_lift",True)):
            m[label]=any(o[name] is not None for k,o in d["objects"].items() if not condition or k in d["goal_objects"])
        records.append(dict(source=d["source"],**m))
    assert len(records)==18
    return {"n":len(records),"records":records,"confusion":{
        x+"_vs_"+y:{name:sum((r[x],r[y])==truth for r in records)
                     for name,truth in (("TP",(True,True)),("FP",(True,False)),("FN",(False,True)),("TN",(False,False)))}
        for x,y in (("closed","target_grasp"),("held_proxy","any_grasp"),("held_proxy","target_grasp"),("lift_proxy","target_lift"))}}


def independent_motor(root):
    records=[]
    for p in sorted((root/"native").glob("*_fixed8.npz")):
        with np.load(p,allow_pickle=False) as z:
            records.append(dict(file=p.name,task=int(z["task"]),init=int(z["init"]),goal=bool(z["success"]),**motion(z["q"],z["action"])))
    assert len(records)==20 and {r["init"] for r in records}=={14,41}
    return {"records":records,"by_task":summary_by(records,["task"],("goal","closed","held_proxy","lift_proxy")),
            "total":tally(records,("goal","closed","held_proxy","lift_proxy"))}


def report(root, destination, result):
    from PIL import Image, ImageDraw, ImageFont
    from PIL.ImageOps import contain
    # Illustrative fixed alternatives from the first listed start and seed, with
    # the baseline native policy at its own first start on the same task name.
    actor = root/"dec29_path_actor/transfer/test"
    cases = [
        ("Familiar | milk into basket",actor/"object_7_18_11_clean_full_geometry.npz"),
        ("Held out | soup and sauce into basket",actor/"10_0_18_11_clean_full_geometry.npz"),
        ("Reference policy | same held-out name",root/"full_chunks_dec25/foundation_clock/native/t00_i14_fixed8.npz"),
        ("Held out | soup into basket",actor/"90_50_18_11_clean_full_geometry.npz"),
    ]
    font=ImageFont.truetype("DejaVuSans.ttf",17)
    image=Image.new("RGB",(890,4*139),(247,247,244));draw=ImageDraw.Draw(image)
    for i,(title,path) in enumerate(cases):
        with np.load(path,allow_pickle=False) as data:
            tick=data["frames"] if "frames" in data else data["frame_times"]
            rgb=data["rgb"]
            draw.text((10,i*139+6),title,fill=(24,38,44),font=font)
            draw.text((10,i*139+32),"Goal reached" if bool(data["success"]) else "Timed out",fill=(36,77,66),font=font)
            for j,k in enumerate(np.round(np.linspace(0,len(rgb)-1,4)).astype(int)):
                view=contain(Image.fromarray(rgb[k]),(114,114))
                x=343+135*j;y=i*139+4
                image.paste(view,(x,y));draw.text((x,i*139+116),f"t = {int(tick[k])}",fill=(24,38,44),font=font)
    image.save(destination/"native-examples.jpg",quality=91)
    cells=result["by_group"]
    body=[]
    def para(s):
        body.append("<p>"+s+"</p>")
    def table(h,rows):
        body.append("<table><thead><tr>"+"".join("<th>"+escape(x)+"</th>" for x in h)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in r)+"</tr>" for r in rows)+"</tbody></table>")
    body.append("<h1>Where the placement policy failed</h1>")
    para("The ACT policy seldom reached an object-placement milestone on unfamiliar instructions. On the 60 clean LIBERO-10 episodes the geometric policy recorded two changes in an official goal predicate. It turned on a stove at step 443 and closed a drawer at step 377. In all 60 it ran to the time limit without placing either requested object in its goal location.")
    table(["Geometry ACT, clean","Episodes","Sustained close","Close by 140","New goal clause","New on/in placement","Task completed"],
        [[name,*[cells[g+"/clean/full_geometry"][k] for k in ("n","closed","close140","any_new","placed","goal")]] for g,name in (("familiar","6 familiar instructions"),("long","10 LIBERO-10 instructions"),("new","2 new LIBERO-90 instructions"))])
    para("All four independently scored controller variants and both disturbance conditions together produced zero official placements on 576 held-out trajectories. Seven trajectories achieved a new goal clause. Five closed the bottom drawer and two turned on the stove. All 576 timed out. Reset-true clauses were removed before counting progress.")
    para("Single-clause placement instructions isolate task complexity. On five familiar pick-and-place instructions, geometry issued a sustained close in 30/30 clean trials and placed the requested object in 23. For the held-out book, soup and bowl placements, the figures were 5/18 and 0/18. The familiar drawer-opening task was excluded. Object, scene and training exposure still differ across these instructions.")
    body.append('<img style="width:100%;height:auto" src="native-examples.jpg" alt="Native simulator frames at four points during three ACT runs and a distinct reference policy run">')
    para("These four examples use a fixed fit and first archived initialization. Each strip spans its own recorded episode. The independent π0.5 reference uses initialization 14, compared with 18 for ACT. Across all ten LIBERO-10 names, π0.5 with fixed eight-step plans commanded a sustained close in 20/20 and solved 19/20. Its weights, training exposure, observations and episode starts differ.")
    body.append("<h2>Did moving the boundary help acquisition?</h2>")
    para("The geometric clock produced a sustained close on six long-task trials where the fixed-clock control never closed, and missed one that the control closed. Both produced zero official placements. Using the same ACT architecture, the directly learned clock closed on 15/60 and the unchanged ACT prior on 19/60. The geometric clock closed on 20/60. Four of the ten long task names saw zero sustained closes across both starts and all three geometric fits. Every full-clock pair shared its actual initial simulator and camera fingerprint.")
    body.append("<h2>How much can gripper telemetry establish?</h2>")
    para("A sustained close requires five consecutive commands over +0.5. The hold proxy requires the measured jaw span to remain at least 18 mm for five ticks after the first 12 consecutive closing ticks. The lift proxy also requires 25 mm upward movement of the wrist from the start of the command. These observations cannot identify which object the fingers touch.")
    lab=result["labels"]["confusion"]
    table(["Signal vs named target evidence","True positive","False positive","False negative","True negative"],[[n,*[lab[k][v] for v in ("TP","FP","FN","TN")]] for n,k in (("Closing vs target grasp","closed_vs_target_grasp"),("Finger span vs target grasp","held_proxy_vs_target_grasp"),("Span and wrist rise vs target lift","lift_proxy_vs_target_lift"))])
    para("The calibration used all 18 previously replay-verified contact-labelled controls on six familiar tasks, spanning three motor conditions. Every run commanded a close. Eleven had an actual named target grasp and lift. The stricter lift proxy detected four of those eleven and had no false positives in this small set. Absence of that signal therefore cannot establish absence of contact or a grasp. On held-out clean ACT trajectories, the strongest supported statements concern commands, timeouts and official goal clauses.")
    para("The 864 transfer traces are the complete full-source geometry, direct, fixed and original ACT panel, across 18 instructions, two native initializations, three fit seeds and two disturbance conditions. Group totals include repeated fits and starts; the 576 failures span 12 distinct unseen instructions. The clean comparison uses the full registered cohorts, including successes. Early closure was separately truncated at 140 controls to check opportunity. Raw contact forces, target object poses and subgoal labels beyond the official predicates were unavailable for this panel.")
    body.append('<p><a href="trials.csv">Per-episode data</a> · <a href="audit.json">Per-instruction and paired counts</a></p>')
    (destination/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Where the placement policy failed</title><style>body{max-width:900px;margin:4rem auto;padding:0 1rem;font:17px/1.5 system-ui;color:#182d30}h1,h2{line-height:1.12}table{border-collapse:collapse;width:100%;font-size:15px;margin:1.2rem 0}td,th{text-align:left;padding:.42rem;border-bottom:1px solid #cad4d1}th{vertical-align:bottom;background:#f0f4f0}a{color:#275a65}</style>'+"".join(body))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cohort=args.archive/"dec29_path_actor/transfer"
    rows=select_rows(cohort)
    clean=[r for r in rows if r["stress"]=="clean"]
    geo=[r for r in clean if r["arm"]=="full_geometry"]
    pick=[r for r in clean if r["place_task"] and r["clauses"]==1]
    with (args.out/"trials.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(native_source_evidence_sha=sha(cohort/"evidence.sha256"),analysis_sha=sha(Path(__file__)),
                n=len(rows),by_group=summary_by(rows,["group","stress","arm"]),
                per_instruction=summary_by(clean,["group","suite","task","arm"]),
                comparable_single_placement=summary_by(pick,["group","arm"]),
                by_clause_count=summary_by(clean,["group","clauses","arm"]),
                by_first_milestone=summary_by(geo,["group","any_new"],("goal","closed","held_proxy","lift_proxy")),
                by_closed=summary_by(geo,["group","closed"],("goal","any_new","held_proxy","lift_proxy")),
                fixed_window=summary_by(clean,["group","arm"],("close140","new_by140")),
                by_failure=summary_by(geo,["group","goal"]),
                pairs=paired(rows),labels=independent_labels(args.archive/"dec28_policy/corrective"),
                foundation=independent_motor(args.archive/"full_chunks_dec25/foundation_clock"))
    result["fresh_clause_identity"]=dict(Counter((r["group"]+"/"+r["clause_names"]) for r in geo if r["any_new"]))
    encode(args.out/"audit.json",result)
    report(args.archive,args.out,result)


if __name__=="__main__":
    main()
