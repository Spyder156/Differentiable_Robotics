"""Count physical outcomes by task, seed and motor, with shared-start and task-cluster audits."""
from collections import defaultdict
from functools import lru_cache
import csv
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=65536)
def read_trial(path, stamp):
    with np.load(path) as z:
        cuts=z["launch"] if "launch" in z else (z["starts"] if "starts" in z else z["start"])
        key="start" if "launch" in z else "initial"
        return dict(goal=int(z["success"]),steps=int(z["steps"]),calls=len(cuts),reset=z[key].tolist())


def task_effect(rows):
    task=defaultdict(list)
    for r in rows:task[r["suite"],r["task"]].append(r["goal_a"]-r["goal_b"])
    effects=np.array([np.mean(q)*100 for q in task.values()])
    rng=np.random.default_rng(751207)
    ix=rng.integers(len(effects),size=(10000,len(effects)))
    return round(float(effects.mean()),2),np.quantile(effects[ix].mean(-1),[.025,.975]).round(2).tolist()


def summary(rows):
    n=len(rows)
    if not n:return None
    a=sum(r["goal_a"] for r in rows);b=sum(r["goal_b"] for r in rows)
    gain=sum(r["goal_a"]>r["goal_b"] for r in rows)
    loss=sum(r["goal_a"]<r["goal_b"] for r in rows)
    task_mean,interval=task_effect(rows)
    # Repeated runs on one instruction share its object and goal. Keep both axes visible.
    per_seed = {}
    task_deltas = defaultdict(int)
    for r in rows:
        seed = r["seed"]
        entry = per_seed.setdefault(seed, dict(n=0, goals=[0, 0], only=[0, 0]))
        entry["n"] += 1
        entry["goals"][0] += r["goal_a"]
        entry["goals"][1] += r["goal_b"]
        difference = r["goal_a"] - r["goal_b"]
        entry["only"][0] += int(difference > 0)
        entry["only"][1] += int(difference < 0)
        task_deltas[r["suite"], r["task"]] += difference
    balance = dict(favor_a=sum(d > 0 for d in task_deltas.values()),
                   tied=sum(d == 0 for d in task_deltas.values()),
                   favor_b=sum(d < 0 for d in task_deltas.values()))
    return dict(n=n,tasks=len(task_deltas),goals=[a,b],only=[gain,loss],by_seed=per_seed,instruction_balance=balance,
                either=a+loss,neither=n-a-loss,delta_pp=round(100*(a-b)/n,2),task_mean_pp=task_mean,paired_task_interval_pp=interval,
                pooled_steps=[sum(r["steps_"+j] for r in rows) for j in "ab"],
                paid=[sum(r["calls_"+j] for r in rows) for j in "ab"],
                strict_reset=sum(r["reset_same"] for r in rows),physics_reset=sum(r["physics_same"] for r in rows),
                seeds=sorted({r["seed"] for r in rows}))


def build(root):
    spec=json.loads((root/"native/protocol.json").read_text());out=root/"overview";out.mkdir(exist_ok=True)
    cases=spec["final"]["cases"]+spec["stress"]["cases"]
    cache={};rows=[];groups={}
    def read(p):
        if p not in cache:
            try:
                st = p.stat()
            except FileNotFoundError:
                cache[p] = None
            else:
                cache[p] = read_trial(p, (st.st_size, st.st_mtime_ns))
        return cache[p]
    def compare(name,seeds,fn,scope=cases):
        here=[]
        for c in scope:
            for seed in seeds:
                path_a,path_b=fn(c,seed)
                a,b=read(path_a),read(path_b)
                if a is None or b is None:continue
                r=dict(comparison=name,suite=c["suite"],task=c["task"],layout=c["init"],case=c["id"],seed=seed,
                       cohort="nominal" if not c["dy"] else "shift",path_a=str(path_a.relative_to(root)),path_b=str(path_b.relative_to(root)),
                       reset_same=int(a["reset"]==b["reset"]),physics_same=int(a["reset"][0]==b["reset"][0]),
                       goal_a=a["goal"],goal_b=b["goal"],steps_a=a["steps"],steps_b=b["steps"],calls_a=a["calls"],calls_b=b["calls"])
                here.append(r);rows.append(r)
        if not here:return
        groups[name]={"nominal":summary([r for r in here if r["cohort"]=="nominal"]),
                      "familiar":summary([r for r in here if r["cohort"]=="nominal" and r["suite"]!="10"]),
                      "withheld_in_miniature":summary([r for r in here if r["cohort"]=="nominal" and r["suite"]=="10"]),
                      "shift":summary([r for r in here if r["cohort"]=="shift"])}
    def released(c,draw,dt):return root/"reference/trials"/f"{c['id']}_fixed{dt}_draw{draw}.npz"
    compare("pi05 / fixed8 vs fixed10",(11,22),lambda c,s:(released(c,s,8),released(c,s,10)))
    def flow(c,s,variant,tag,step):return root/variant/"native"/f"step{step}_seed{s}"/f"{c['id']}_{tag}.npz"
    for variant in ("flow","anticipation"):
        for step in ((600,2400,9600) if variant=="flow" else (9600,)):
            for compared in ("fixed_live","turn_at10","direct_live","turn_donor"):
                compare(f"{variant} {step} / turn vs {compared}",(11,22,33),
                        lambda c,s:(flow(c,s,variant,"turn_live",step),flow(c,s,variant,compared,step)))
    for mode in ("fixed","turn","direct"):
        tag=mode+"_live"
        for reference in ("flow","anticipation_controls/no_sensor_loss","anticipation_controls/no_action_input"):
            compare("Anticipation "+mode+" vs "+reference,(11,22,33),
                    lambda c,s:(flow(c,s,"anticipation",tag,9600),flow(c,s,reference,tag,9600)))
    for mode in ("turn", "direct"):
        for arm in ("clean", "opposite"):
            compare(f"Anticipation displacement / {mode} vs {arm} tape", (11,22,33),
                    lambda c,s:(flow(c,s,"anticipation",mode+"_live",9600),flow(c,s,"disturbance_tapes",mode+"_"+arm,9600)),
                    spec["stress"]["cases"])
    prospective = root / "tape_replication/tape_replication.json"
    if prospective.exists():
        scenes = json.loads(prospective.read_text())["scenes"]
        for group in ("replication", "additional_instructions"):
            new_cases = [dict(**scene, id=f"{scene['suite']}_t{scene['task']:02d}_i{scene['init']:02d}_{tag}", dy=dy)
                         for scene in scenes if scene["group"] == group for tag,dy in (("yneg",-.03),("ypos",.03))]
            for a,b in (("turn_live","turn_opposite"),("direct_live","direct_opposite"),("turn_live","turn_clean"),
                        ("direct_live","direct_clean"),("turn_live","turn_at10"),("turn_live","direct_live"),("turn_live","fixed_live")):
                compare(f"Prospective disturbance {group} / {a} vs {b}", (11,22,33),
                        lambda c,s:(flow(c,s,"tape_replication",a,9600),flow(c,s,"tape_replication",b,9600)), new_cases)
    def small(c,s,stage,tag):
        cohort="stress" if c["dy"] else "final"
        return root/"native"/cohort/str(stage)/"trials"/tag.replace("#",str(s))/(c["id"]+".npz")
    for step in (600,2400,9600):
        for compared in ("fixed_#_live","conventional_#_live","turn_#_at10","direct_#_live","turn_#_donor","turn_#_source_mean","turn_#_rotated"):
            compare(f"INERTIA {step} / turn vs {compared}",(11,22,33),
                    lambda c,s:(small(c,s,step,"turn_#_live"),small(c,s,step,compared)))
    for family,step,turn,others in (
        ("intact",2400,"turn",("fixed_11_live","direct_11_live","turn_11_donor","turn_11_at10")),
        ("literal",9600,"magnitude",("magnitude_stop_11_live","magnitude_11_donor","magnitude_11_at10"))):
        def family_path(c, tag):
            cohort="stress" if c["dy"] else "final"
            return root/"native"/family/cohort/str(step)/"trials"/tag/(c["id"]+".npz")
        for tag in others:
            compare(f"{family} {step} / {turn} vs {tag}",(11,),
                    lambda c,s:(family_path(c,turn+"_11_live"),family_path(c,tag)))
    online=root/"native/native_rate/final/9600/trials"
    nominal=spec["final"]["cases"]
    for tag,path in (("direct",online/"direct_11_live"),("same_motor_donor",online/"turn_11_donor"),
                     ("fixed10",root/"native/final/9600/trials/fixed_11_live"),
                     ("original_threshold",root/"native/final/9600/trials/turn_11_live")):
        compare("native-calibrated INERTIA / turn vs "+tag,(11,),
                lambda c,s:(online/"turn_11_live"/(c["id"]+".npz"),path/(c["id"]+".npz")),nominal)
    for name,folder,roster,key in (
        ("Independent calibrated INERTIA","rate_replication/final/9600","cost_confirmation.json","cases"),
        ("Reserved full-width INERTIA","reserve/final/2400","reserve/weights_lock.json","case_rows")):
        reg=root/"native"/roster
        if not reg.is_file():continue
        enrolled=json.loads(reg.read_text())[key];data=root/"native"/folder/"trials"
        for tag in ("turn_11_donor","fixed_11_live","direct_11_live"):
            compare(name+" / turn vs "+tag,(11,),lambda c,s:(data/"turn_11_live"/(c["id"]+".npz"),data/tag/(c["id"]+".npz")),enrolled)
    for variant in ("demo","visited"):
        for tag in ("fixed_live","direct_live","turn_donor"):
            compare(f"correction {variant} / turn vs {tag}",(11,),
                    lambda c,s:(flow(c,s,"correction/"+variant,"turn_live",13200),flow(c,s,"correction/"+variant,tag,13200)))
    for tag in ("fixed_live","direct_live","turn_live"):
        compare(f"visited vs demonstration labels / {tag}",(11,),
                lambda c,s:(flow(c,s,"correction/visited",tag,13200),flow(c,s,"correction/demo",tag,13200)))
    for tag in ("fixed_live","direct_live","turn_live","turn_donor"):
        compare("consistent vs redrawn noise / "+tag,(11,),lambda c,s:(flow(c,s,"overlap",tag,9600),flow(c,s,"flow",tag,9600)))
    for tag in ("fixed_live","direct_live","turn_donor"):
        compare("consistent noise / turn vs "+tag,(11,),lambda c,s:(flow(c,s,"overlap","turn_live",9600),flow(c,s,"overlap",tag,9600)))
    for dt in (8,10):
        compare("released consistent vs redrawn noise / fixed"+str(dt),(11,),
                lambda c,s:(root/"overlap_reference/trials"/f"{c['id']}_fixed{dt}_draw11.npz",released(c,s,dt)))
    for step in (600,2400,9600,19200,38400):
        for a,b in (("turn_live","stock_live"),("turn_live","stock_matched_live"),("turn_live","mixed_fixed_live"),
                    ("turn_live","direct_live"),("turn_live","turn_at8"),("turn_live","turn_donor"),
                    ("mixed_fixed_live","stock_matched_live")):
            compare(f"upstream mini {step} / {a} vs {b}",(11,22,33),
                    lambda c,s:(flow(c,s,"pi_mini",a,step),flow(c,s,"pi_mini",b,step)))
    feedback_cases=[dict(c,init=27,id=f"{c['suite']}_t{c['task']:02d}_i27_nominal") for c in nominal if c["init"]==18]
    for a,b in (("motion_turn_live","command_turn_live"),("motion_direct_live","command_direct_live"),
                ("motion_fixed_live","command_fixed_live"),("motion_turn_live","stock_live"),
                ("motion_turn_live","stock_matched_live"),("motion_turn_live","motion_fixed_live"),
                ("motion_turn_live","motion_direct_live"),("motion_turn_live","motion_turn_at8"),
                ("command_turn_live","command_turn_at8"),("motion_fixed_live","stock_matched_live")):
        compare(f"Measured feedback / {a} vs {b}", (11,22,33),lambda c,s:(
            flow(c,s,"feedback_repair",a,43200),flow(c,s,"feedback_repair",b,43200)),feedback_cases)
    for tag in ("turn","direct"):
        compare("released binary reward / "+tag,(11,),
                lambda c,s:(root/"binary/true/target"/(c["id"]+"_"+tag+".npz"),root/"binary/masked/target"/(c["id"]+"_"+tag+".npz")))
    def teacher(c,tag):return root/"teacher/target"/(c["id"]+"_"+tag+".npz")
    def slip(c,tag):return root/"slip/target"/(c["id"]+"_"+tag+".npz")
    for m in ("turn","direct"):
        compare("Lift disturbance / "+m+" vs own clean timing",(11,),lambda c,s:(slip(c,m+"_live"),slip(c,m+"_borrowed")),nominal)
    for tag in ("fixed","direct"):
        compare("Lift disturbance / turn vs "+tag,(11,),lambda c,s:(slip(c,"turn_live"),slip(c,tag+"_live")),nominal)
    for other in ("donor","fixed","direct"):
        compare("pi05 + timing / turn vs "+other,(11,),lambda c,s:(teacher(c,"turn"),teacher(c,other)))
    calendar=root/"calendar/registration.json"
    if calendar.is_file():
        cases_new=json.loads(calendar.read_text())["cases"]
        def calendar_path(c,tag):return root/"calendar/target"/(c["id"]+"_"+tag+".npz")
        for tag in ("fixed8","fixed10","rotated_turn","tape_direct","live_direct","live_turn"):
            compare("New layouts, released geometric tape vs "+tag,(33,),lambda c,s:(calendar_path(c,"tape_turn"),calendar_path(c,tag)),cases_new)
    compare("pi05 / fixed8 reproducibility across controllers",(11,),lambda c,s:(teacher(c,"fixed"),released(c,s,8)))
    compare("pi05 vs INERTIA / original matched layout",(11,),lambda c,s:(released(c,s,10),small(c,s,9600,"turn_#_live")))
    compare("pi05 vs flow / original matched layout",(11,),lambda c,s:(released(c,s,10),flow(c,s,"flow","turn_live",9600)))
    with (out/"paired_trials.part").open("w") as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/"paired_trials.part").replace(out/"paired_trials.csv")
    (out/"paired_summary.part").write_text(json.dumps(groups,indent=2)+"\n")
    (out/"paired_summary.part").replace(out/"paired_summary.json")
    print(len(groups),"comparisons",len(rows),"matched records",len(cache),"paths queried")


if __name__=="__main__":
    import sys
    build(Path(sys.argv[1]))

