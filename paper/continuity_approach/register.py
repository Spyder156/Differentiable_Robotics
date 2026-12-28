"""Register complete semantically unambiguous tasks and independent successful grasp sources."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
h=Path(sys.argv[1]);out=h/"continuity_approach";out.mkdir(exist_ok=True)
acq=h/"continuity_acquisition";rows=json.loads((acq/"per_trial.json").read_text());g=json.loads((h/"continuity_grip/protocol.json").read_text())
cases=[]
for c in g["cohort"]:
    sample=next(r for r in rows if r["variant"]=="normal" and r["arm"]=="geometry" and not r["key"].startswith("original") and r["suite"]==c["suite"] and r["task"]==c["task"])
    if len(sample["targets"])==1:cases.append(dict(**{k:v for k,v in c.items() if k!="init"},init=32,target=sample["targets"][0]))
assert len(cases)==11 and sum(x["group"]=="familiar" for x in cases)==5
targets=sorted({c["target"] for c in cases});providers={}
for n in targets:
    candidates=[]
    for a in rows:
        if a["variant"]!="normal" or a["key"].startswith("original") or a["arm"] not in ("pi05","geometry"):continue
        if a["arm"]=="geometry" and a["group"]!="familiar":continue
        if not a["goal"]:continue
        for obj in a.get("per_object",[]):
            if obj["target"]==n and obj["first_held_lift"] is not None:candidates.append(a["key"])
    assert candidates,n
    # Limit compute and give all objects equal maximum source exposure. Use first three
    # lexicographic successes (independent init 14,41,18,43). No fresh decisions used.
    providers[n]=sorted(set(candidates))[:3]
proto=dict(cohort=cases,grasp_reference_sources=providers,source_study="original successful pre-existing nominal pi0.5 and familiar ACT replay actions with a verified intended-object grasp and 25mm held lift; previously scored instructions deliberately reused for diagnostic geometry",
        variants=["parent","close","xyz","xyz_close","rotated_close"],native=55,init=32,seed=11,window=70,
        arm_rule="Fixed 70-tick single intervention at first t>=8 within 14cm of the independently measured wrist grasp point on the actual warm ACT baseline. If unavailable, use the minimum distance through the first 160 eligible baseline controls. Start by the source horizon minus 70. First 16 ticks track 6 cm above the ideal grasp; next 36 track actual object-local grasp point; last 18 rise 7 cm from the last target point. XYZ=clip(14*world_error,-0.8,0.8) per axis. Other arm axes remain predicted by warm ACT. No privileged orientation correction.",
        fingers="Close and combined arms hold fingers open for first 38 intervention ticks, then closed to interval end. Ordinary and xyz-only use live ACT grip. All variants resume own live ACT after window. Not a deployable controller.",
        sham="Rotate measured combined arm's issued XY command by exactly +/-90 degrees (deterministic per case) over the same 70 ticks; retain actual Z and same timed gripper. This matches every XYZ command's magnitude, commanded vertical row, number of permitted changes and phase. If a solution ended during the intervention, compare matched shared commands, record any shortened tail.",
        source_template="For each source trajectory, use the object-local wrist offset measured at the first true bilateral target grasp in the continuous grasp segment preceding its first 25mm held lift. Rotate each offset by the current quaternion. Median across up to three sources per target model. Policy task target name and pose and the matching grasp example are privileged.",
        endpoints="Official goal until simulator timeout or success, placed, target touch/grasp/held lift/release, sham magnitude parity, exact pre-window physics, held-out six vs familiar five separately. All five get same parent vision, measured state, language, fixed10 planner and applied previous actions.")
(out/"protocol.json").write_text(json.dumps(proto,indent=2)+"\n")
print(len(cases),len(providers),list(providers))
