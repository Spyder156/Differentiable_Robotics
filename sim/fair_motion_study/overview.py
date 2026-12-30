"""Build a self-contained, offline comparison from paired native rollout files."""
import argparse
import base64
import io
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sampled(array):
    return np.asarray(array).astype(float).round(4).tolist()


def replay(path):
    with np.load(path) as z:
        native="launch" in z
        event=None
        if "views" in z:
            frames=z["views"]
            ticks=sorted(set(range(0,len(frames),6))|{len(frames)-1})
            f,w=frames[ticks,0],frames[ticks,1]
            if "_" in str(z["branch"]):event=dict(tick=64,label="Controller handoff")
        else:
            f,w=(z["rgb"],z["wrist_rgb"]) if native else (z["front"],z["wrist"])
            ticks=z["frames"].tolist()
        if "physics" in z:
            pulse=json.loads(str(z["physics"]))["trigger"]
            if pulse is not None:event=dict(tick=pulse,label="Force starts")
        if "movement" in z:
            shift=json.loads(str(z["movement"]))
            if shift:
                event=dict(tick=shift["first_changed_observation"],label=f"Object moved {1000*shift['dy']:+.0f} mm")
        columns=8;step=128;side=64
        sheet=Image.new("RGB",(columns*step,side*((len(ticks)+columns-1)//columns)))
        for i,(left,right) in enumerate(zip(f,w)):
            x=(i%columns)*step;y=(i//columns)*side
            for dx,view in ((0,left),(side,right)):
                sheet.paste(Image.fromarray(view).resize((side,side),Image.Resampling.LANCZOS),(x+dx,y))
        packed=io.BytesIO()
        sheet.save(packed,"JPEG",quality=86,subsampling=0)
        cuts=z["launch" if native else ("starts" if "starts" in z else "start")].tolist()
        action=z["a" if "a" in z else "action"]
        score=z["scores"] if "scores" in z else []
        return dict(file=path.name,task=str(z["task_name" if native else "instruction"]),
                    goal=int(z["success"]),steps=len(action),frames=ticks,cuts=cuts,event=event,
                    gripper=sampled(action[:,-1]),finger=sampled(z["q"][:,-2:]),
                    motion=sampled(action[:,:3]),score=[round(float(v),4) if np.isfinite(v) else None for v in score],
                    image="data:image/jpeg;base64,"+base64.b64encode(packed.getvalue()).decode())


@lru_cache(maxsize=16384)
def outcome(path, stamp):
    with np.load(path) as z:
        key = next(k for k in ("launch", "starts", "start") if k in z)
        return int(z["success"]), int(z["steps"]), len(z[key])


def family(name,cases,first,second):
    row={"name":name,"pairs":[],"n":0,"counts":[0,0],"steps":[0,0],"paid":[0,0],"discordant":[0,0],"selection":""}
    eligible=[]
    for case in cases:
        paths=[pattern(case) for pattern in (first,second)]
        if not all(p.is_file() for p in paths):continue
        goals=[];counts=[];steps=[]
        for p in paths:
            st=p.stat()
            goal,steps_used,queries=outcome(p,(st.st_mtime_ns,st.st_size))
            goals.append(goal);steps.append(steps_used);counts.append(queries)
        row["n"]+=1
        for i in (0,1):
            row["counts"][i]+=goals[i];row["paid"][i]+=counts[i];row["steps"][i]+=steps[i]
            row["discordant"][i]+=int(goals[i]>goals[1-i])
        eligible.append((case,goals[0]-goals[1],goals[0],paths))
    if not eligible:return None
    # One alphabetically first example per outcome category, illustrated after enrollment.
    for category in ((1,1),(-1,0),(0,1),(0,0)):
        found=next((v for v in eligible if v[1:3]==category),None)
        if found:
            case,delta,goal,files=found
            row["pairs"].append(dict(case=case,streams=[replay(p) for p in files]))
    row["selection"]="First case by ID in each observed paired outcome category."
    row["planned_cases"]=len(cases)
    return row


def build(root):
    spec=json.loads((root/"native/protocol.json").read_text())
    panel=sorted(c["id"] for c in spec["final"]["cases"])
    families=[]
    def add(name,a,b,labels,cases=panel):
        row=family(name,sorted(cases),a,b)
        if row:
            row["labels"]=labels;families.append(row)
    def classic(path,folder,key):return lambda case: path/folder/(case+key+".npz")
    public=root/"reference"
    add("Released π0.5 · same motor",classic(public,"trials","_fixed8_draw11"),classic(public,"trials","_fixed10_draw11"),
        ["Every 8 ticks","Every 10 ticks"])
    for slug,title in (("flow","Conditional flow from scratch"),("anticipation","Action-conditioned sensory prediction"),("overlap","Consistent noise across action horizons")):
        path=root/slug/"native/step9600_seed11"
        for other,suffix in (("Same motor, other layout’s timing","turn_donor"),("Direct learned gate","direct_live"),("Fixed 10, jointly trained","fixed_live")):
            add(title+" · "+other,classic(path,"","_turn_live"),classic(path,"","_"+suffix),["Geometric timing",other])
    native=root/"native"
    stress=sorted(c["id"] for c in spec["stress"]["cases"])
    def by_seed(folder, tag, steps=9600):
        def locate(key):
            seed,case=key.split(" / ",1)
            return folder/"native"/f"step{steps}_seed{seed}"/f"{case}_{tag}.npz"
        return locate
    def physical_pairs(slug, title, cases, live_source):
        keys=[f"{seed} / {case}" for seed in (11,22,33) for case in cases]
        add(title, by_seed(live_source,"turn_live"),by_seed(root/slug,"turn_opposite"),
            ["Live geometric timing","Same motor, opposite displacement’s timing"],keys)
    physical_pairs("disturbance_tapes","Opposite displacement · original six instructions",stress,root/"anticipation")
    replication=root/"tape_replication"
    if (replication/"tape_replication.json").is_file():
        enrolled=json.loads((replication/"tape_replication.json").read_text())["scenes"]
        for group,label in (("replication","Fresh layouts"),("additional_instructions","Additional instructions")):
            cases=[f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}" for c in enrolled if c["group"]==group for tag in ("yneg","ypos")]
            physical_pairs("tape_replication","Opposite displacement · "+label,cases,replication)
    repair=root/"feedback_repair"
    if (repair/"measured_feedback.json").is_file():
        keys=[f"{seed} / {c['suite']}_t{c['task']:02d}_i27_nominal"
              for seed in (11,22,33) for c in spec["final"]["cases"] if c["init"]==18]
        for other,label in (("command_turn_live","Issued-command history"),("stock_matched_live","Stock with matched action loss")):
            add("Upstream model on layout 27 · "+label,
                by_seed(repair,"motion_turn_live",43200),by_seed(repair,other,43200),["Measured motion, geometric timing",label],keys)
    shifted=native/"stress/9600/trials"
    for tag,label in (("turn_11_donor","Other layout’s timing"),("turn_11_at10","Same motor at fixed 10"),("direct_11_live","Direct learned gate")):
        add("Displaced object · INERTIA miniature · "+label,classic(shifted,"turn_11_live",""),classic(shifted,tag,""),
            ["Live geometric timing",label],stress)
    for folder,title in (("final/9600","INERTIA miniature"),("intact/final/2400","Full-width INERTIA")):
        path=native/folder/"trials"
        for tag,label in (("turn_11_donor","Same motor, other layout’s timing"),("direct_11_live","Direct learned gate"),("fixed_11_live","Fixed 10, jointly trained")):
            add(title+" · "+label,classic(path,"turn_11_live",""),classic(path,tag,""),["Geometric timing",label])
    online=native/"native_rate/final/9600/trials"
    for other,label in ((online/"direct_11_live","Direct learned gate"),(online/"turn_11_donor","Other layout’s timing"),
                        (native/"final/9600/trials/fixed_11_live","Fixed 10")):
        add("Source-budget-matched INERTIA · "+label,classic(online,"turn_11_live",""),classic(other,"",""),["Geometric timing",label])
    for arm in ("demo","visited"):
        path=root/"correction"/arm/"native/step13200_seed11"
        for tag,label in (("turn_donor","Other layout’s timing"),("fixed_live","Fixed 10"),("direct_live","Direct learned gate")):
            add("Flow with "+arm+" labels · "+label,classic(path,"","_turn_live"),classic(path,"","_"+tag),["Geometric timing",label])
    for step in (2400,9600,38400):
        path=root/"pi_mini/native"/f"step{step}_seed11"
        for tag,label in (("stock_live","Stock fixed 8"),("mixed_fixed_live","Mixed fixed 8"),("direct_live","Direct learned gate"),("turn_donor","Other layout’s timing")):
            add(f"Upstream OpenPI miniature · {step:,} updates · "+label,classic(path,"","_turn_live"),classic(path,"","_"+tag),["Geometric timing",label])
    t=root/"teacher/target"
    handoff=root/"correction/source"
    handoff_cases=[f"{suite}_t{task:02d}_i07" for suite in ("spatial","object","goal") for task in range(10)]
    for first,last,label in (("mini","teacher","Miniature to released"),("teacher","mini","Released to miniature")):
        hybrid=first+"_"+last
        add("Motor exchange at tick 64 · "+label,classic(handoff,"","_"+hybrid),classic(handoff,"","_"+first),
            [label,("Miniature throughout" if first=="mini" else "Released throughout")],handoff_cases)
    slip=root/"slip/target"
    for mode in ("turn","direct"):
        add("After a verified lift · "+mode+" timing",classic(slip,"","_"+mode+"_live"),classic(slip,"","_"+mode+"_borrowed"),
            ["Live timing on disturbed scene","Own clean-scene timing"],[c["id"] for c in spec["final"]["cases"] if c["suite"] in ("object","spatial")])
    for other,label in (("donor","Other layout’s timing"),("fixed","Fixed 8"),("direct","Direct learned gate")):
        add("Released π0.5 with outcome-trained timing · "+label,classic(t,"","_turn"),classic(t,"","_"+other),["Geometric timing",label])
    pilot=native/"pilot/trials"
    cases=[p.stem for p in (pilot/"reward_fixed_turn_11_live").glob("*.npz")]
    add("Earlier geometric pilot · paired timing control",classic(pilot,"reward_fixed_turn_11_live",""),classic(pilot,"reward_fixed_turn_11_donor",""),
        ["Geometric timing","Same motor, other layout’s timing"],cases)
    payload=json.dumps(families,separators=(",",":"),ensure_ascii=False).replace("</","<\\/")
    out=root/"overview";out.mkdir(exist_ok=True)
    page=Path(__file__).with_name("overview.html").read_text().replace("__ROLLOUT_DATA__",payload)
    tmp=out/"index.part";tmp.write_text(page);tmp.replace(out/"index.html")
    summary=[{k:v for k,v in f.items() if k!="pairs"} for f in families]
    (out/"paired.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    print([(f["name"],f["n"],f["counts"]) for f in families])


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path)
    build(parser.parse_args().root)

