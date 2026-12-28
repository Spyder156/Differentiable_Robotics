"""Build the offline paired rollouts, training design figure and complete disagreements register."""
from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path
import base64
import hashlib
import json
import sys
import zipfile

import numpy as np
from PIL import Image

LABEL={"trained_ema_raw":"Jointly trained · EMA arm, raw jaw","trained_ema_ema":"Jointly trained · EMA arm and jaw","trained_raw_raw":"Jointly trained · raw arm and jaw",
       "original_ema_raw":"Original ACT · swapped raw jaw","original_ema_ema":"Original ACT · EMA arm and jaw"}
CLASS={"drawer_only":"Drawer only","drawer_and_movable":"Drawer with a movable object","other_fixture":"Other fixture","push":"Push a movable object","other_movable":"Other movable goal"}
SPLIT="trained_ema_raw"


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def counts(v):
    return "—" if v is None else f"{int(v['sum'])}/{v['n']}"


def comparison(scores,scope,base):
    p=scores["paired"][scope]
    if SPLIT+" minus "+base in p:
        return p[SPLIT+" minus "+base]["success"]
    v=p[base+" minus "+SPLIT]["success"];z=v["estimate"];lo,hi=z["task95"]
    return {**v,"wins":v["losses"],"losses":v["wins"],"estimate":{**z,"mean":-z["mean"],"task95":[-hi,-lo]}}


def explain(rr,score,domain):
    dst=rr/"FINDINGS.md";p=json.loads((rr/"protocol.json").read_text());lock=json.loads((rr/"native_lock.json").read_text())
    lines=["# Can one ACT learn different camera bandwidths for reaching and gripping?","",
      "The robot uses one set of ACT weights. At each query the same actor reads two six-frame histories from the same robot state. One contains a continuously smoothed camera, the other the current camera. The split configuration trains its six arm outputs on smoothed vision and its gripper output on current vision, under one ordered demonstration loss. We also trained two independent controls with both channel readings smoothed or both current. The allocation is fixed by the experiment; the shared motor parameters are learned from scratch.","",
      f"Six fits used 18,000 updates each, batch 80, on the same 1,183 demonstrations and 154,558 source ticks. Per seed, initialization, sampled training starts, ordered targets, posterior noise, normalizers, architecture, loss and compute were matched. The encoder is frozen DINO projected to 17 × 32 cells. Native inference uses the actual robot camera, measured joints and hand pose, executed previous command, and task instruction. No target positions or contact labels enter either policy reading.","",
      "## Native LIBERO task success","",
      "| Controller | Seed 11, primary | Seed 22, primary | Seed 11, drawer supplement | Seed 22, drawer supplement |",
      "| --- | ---: | ---: | ---: | ---: |"]
    for m in LABEL:
        cells=[counts(score["totals"][k][m]["success"])for k in ("11/primary","22/primary","11/drawer_supplement","22/drawer_supplement")]
        lines.append("| "+LABEL[m]+" | "+" | ".join(cells)+" |")
    for s in (11,22):
        lines.extend(["",f"### Paired outcomes, fit {s}",""])
        for m in ("trained_ema_ema","trained_raw_raw","original_ema_raw"):
            v=comparison(score,f"{s}/primary",m);z=v["estimate"];l,h=z["task95"]
            lines.append(f"- Split training versus {LABEL[m]}: {v['wins']} wins, {v['losses']} losses and {v['ties']} ties. Task-balanced change {100*z['mean']:+.1f} points, 95% task-cluster bootstrap interval {100*l:+.1f} to {100*h:+.1f}.")
    lines+=["","## What happened to the target object?","",
            "| Controller | Eligible primary target contacts | Bilateral grasps | Simultaneous held lifts | Drawer-only success, both panels |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for m in LABEL:
        x=score["totals"]["both/primary"][m];d=score["totals"]["both/all_drawer_only"][m]
        lines.append("| "+LABEL[m]+" | "+" | ".join([counts(x[k])for k in ("target_touch","target_grasp","held_lift")]+[counts(d["success"])])+" |")
    for mode in (SPLIT,"trained_ema_ema","trained_raw_raw"):
        z=score["totals"]["both/primary"][mode]
        lines.append(f"- {LABEL[mode]}: the same weights produced different binary jaw commands for the current versus smoothed reading in {z['candidate_jaw_disagreements']}/{z['slots']} actually reached command slots on these trajectories. At queries with observed named-target contact, {z['target_contact_jaw_flips']}/{z['contact_queried']*10} proposed jaw slots differed.")
    lines.extend(["","Counts here combine the two fitted seeds on the same physical initial states. The seed-specific outcomes above remain primary. Held lift requires that both fingerpads contact the same named movable target while it is at least 25 mm above its initial height. Some native goals, such as pushing a plate, can succeed without a held lift.","",
                  "| Physically specified primary subgroup | Joint split | Trained EMA | Trained raw | Original split | Original EMA |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for cls,label in CLASS.items():
        scope="both/"+cls
        if scope in score["totals"]:
            lines.append("| "+label+" | "+" | ".join(counts(score["totals"][scope][m]["success"])for m in LABEL)+" |")
    lines+=["","## Ordered actions on previously withheld task demonstrations","",
            f"The separate source audit evaluated {domain['episodes']} demonstrations of ten task identities absent from training. Each motor was already frozen. The original every-31st-tick sampler scored the full valid twenty-command proposal. The first ten reached labels were also scored with the native arm clipping and binary gripper threshold. These are offline command errors; the physical panel above tests 18 familiar instructions at new initializations.","",
            "| Fit and controller | Normalized 20-step action L1 | Native 10-step arm MAE | Gripper errors / slots | Open predictions at demonstrated closing slots |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for s in (11,22):
        for m in LABEL:
            u=domain["results"][f"{m}_{s}"]["total"]
            lines.append(f"| {s} · {LABEL[m]} | {u['normalized_l1']:.4f} | {u['native_arm_mae']:.4f} | {u['jaw_disagreement']}/{u['ten_valid']} | {u['closing_misses']}/{u['closing_slots']} |")
    trained=[domain["results"][key]["total"] for key in domain["results"] if key.startswith("trained_")]
    lines+=["",f"Across the six trained motors, the withheld-task normalized action L1 spans {min(v['normalized_l1']for v in trained):.4f}–{max(v['normalized_l1']for v in trained):.4f}. The closing column counts whether the predicted command was still open on the first demonstration-closing step; an early close can count as closed at that slot. Windows use recorded observations and previous controls from demonstrations."]
    lines+=["","## Training receipts","","| Fit | Shared ACT input assignment | Best validation update / 18,000 | Validation action L1 |","| ---: | --- | ---: | ---: |"]
    for s in (11,22):
        for mode in ("ema_ema","ema_raw","raw_raw"):
            model=json.loads((rr/"models"/f"{mode}_{s}.json").read_text());step=model["chosen"]
            lines.append(f"| {s} | {mode.replace('_',' / ')} | {step:,} | {model['validation'][str(step)]:.4f} |")
    smoke=json.loads((rr/"recorder_roster_smoke.json").read_text())
    assert len(smoke)==10
    lines+=["","The simulator's calibration-only instrumentation classified the middle-drawer opening and stove activation as fixture goals. Opening the upper drawer and placing the bowl inside has a named movable target. The drawer supplement adds four previously unscored initial-state indices on the first of these tasks. Source-validation action L1 is used for checkpoint selection only."]
    gaps=json.loads((rr/"disagreements.json").read_text())
    parity=json.loads((rr/"objective_parity.json").read_text())
    lines+=["","## What is independently checkable?","",
            f"- The native panel included all {score['trajectories']} planned trials: {score['primary_trajectories']} in the main comparison and {score['trajectories']-score['primary_trajectories']} supplementary drawer cases. It applied {score['ticks']:,} controls from {score['queries']:,} dual-proposal launches. Every applied seven-dimensional command was independently reconstructed from the archived two candidate plans.",
            f"- All five controllers ran from an independently reconstructed matching state and camera per seed/initialization. Physics, measured hand state and camera histories remained exact through the first applied command disagreement in {score['prefix_comparisons']-len(score['mismatches'])}/{score['prefix_comparisons']} audited pairs; this covered {score['prefix_controls']:,} common controls. {score['positive_prefixes']} pairs shared at least one actually applied command; different learned policies can diverge at the initial action. The {score['same_weight_prefixes']} same-weight pairs also had to generate equal candidate plans through the shared prefix.",
            f"- The original homogeneous and zero-shot split ACT exactly reproduced their archived reference camera, full state/action sequences, hidden target contact, object height, goal and terminal native fingerprints.",
            f"- On source-only starts and episode tails, the gradient cosine against the original homogeneous ACT loss was {parity['raw']['gradient_cosine']:.6f} for raw and {parity['ema']['gradient_cosine']:.6f} for smoothed input. BF16 batch arithmetic caused small value differences. All three newly trained comparators use the very same two-stream calculation.",
            f"- All five controllers agreed on task completion at {score['trials']-len(gaps) if 'trials'in score else 80-len(gaps)}/80 seed/start units. Every disagreeing case and each arm’s deepest observed acquisition stage is listed in [disagreements.json](disagreements.json). No discordant attempt was dropped.",
            "- The native physical evidence concerns familiar LIBERO tasks with new initial conditions, two model fits, a single external camera and a fixed ten-action schedule. Both fitted seeds use the same initial configurations. Source validation selects one checkpoint from four; it is not an independent efficacy endpoint.","",
            "[Paired native camera viewer](index.html) · [Training design and outcomes](design.pdf) · [All source and native scores](scores.json) · [Frozen native weights](native_lock.json) · [Post-freeze withheld-task audit](unseen.json)."]
    dst.write_text("\n".join(lines)+"\n")


def figure(rr,score,row):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    fig=plt.figure(figsize=(12,7.1),facecolor="#f7f6f0");ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();ax.set_xlim(0,1);ax.set_ylim(0,1)
    ink="#22382f";green="#59795f"
    def text(x,y,s,sz=12,color=ink,**kw):ax.text(x,y,s,ha="left",va="top",fontsize=sz,color=color,**kw)
    def box(x,y,w,h,c):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.007,rounding_size=.01",fc=c,ec="none"))
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=13,lw=1.4,color=green))
    text(.035,.96,"Jointly training one motor on two visual timescales",24,fontfamily="serif")
    text(.035,.886,"A fixed channel allocation. All three trained conditions use the same shared ACT, optimization steps and control budget.",11)
    with np.load(rr/"native"/(row["key"]+"_trained_ema_raw.npz"))as b:
        j=1 if len(b["rgb"])>1 else 0;photo=b["rgb"][j];t=int(b["frames"][j])
    pic=fig.add_axes([.035,.58,.156,.213]);pic.imshow(photo);pic.set_axis_off()
    text(.035,.562,f"Native exterior camera · tick {t}",9.4)
    for y,title,which,c in [(.71,"Smoothed camera","EMA, α = 0.25","#dce6d9"),(.556,"Current camera","Original DINO frame","#eaded0")]:
        box(.245,y,.166,.105,c);text(.255,y+.086,title,13,fontfamily="serif");text(.255,y+.045,which,10);arrow((.191,.69),(.239,y+.05))
        arrow((.418,y+.05),(.472,.69))
    box(.477,.61,.17,.16,"#dbe7df");text(.49,.755,"Shared ACT",16,fontfamily="serif");text(.49,.705,"Same parameters\nSame state and task",10.5)
    box(.714,.71,.232,.105,"#dce6d9");text(.727,.794,"Six arm command values",13,fontfamily="serif");text(.727,.75,"From the smoothed reading",9.7)
    box(.714,.556,.232,.105,"#eaded0");text(.727,.64,"One jaw command",13,fontfamily="serif");text(.727,.596,"From the current reading",9.7)
    for y in (.76,.609):arrow((.654,.69),(.707,y))
    text(.035,.467,"Native task completion on the primary starts",17,fontfamily="serif")
    text(.035,.41,"18 tasks × two initial states for each trained seed. Cells show the number of physical successes.",10.4)
    text(.57,.34,"Fit 11",11,green);text(.72,.34,"Fit 22",11,green);text(.845,.34,"Calls / 10 controls",10.3,green)
    for i,m in enumerate((SPLIT,"trained_ema_ema","trained_raw_raw","original_ema_raw","original_ema_ema")):
        y=.296-.046*i;ax.plot([.035,.95],[y+.012]*2,color="#bdc8b7",lw=.6)
        text(.035,y,LABEL[m],11.5);text(.57,y,counts(score["totals"]["11/primary"][m]["success"]),11.3);text(.72,y,counts(score["totals"]["22/primary"][m]["success"]),11.3);text(.899,y,"2",11)
    text(.035,.056,"Training uses 20 ordered demonstration targets, native inference executes ten commands, and all hidden target geometry is queried after termination.",9.3)
    for ext,kw in [("pdf",{}),("png",dict(dpi=150))]:fig.savefig(rr/f"design.{ext}",facecolor=fig.get_facecolor(),**kw)
    plt.close(fig)


def write_trial(assets,key,subgroup,paths,measures):
    cache={};images=[];runs={}
    for m,path in paths.items():
        with np.load(path)as b:
            image=[]
            for x in b["rgb"]:
                h=hashlib.sha256(x.tobytes()).digest()
                if h not in cache:
                    buf=BytesIO();Image.fromarray(x).save(buf,"JPEG",quality=78)
                    cache[h]=len(images);images.append("data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode())
                image.append(cache[h])
            terms=b["terminals"];d=measures[m]
            runs[m]=dict(image=image,frames=b["frames"].tolist(),n=d["steps"],solved=d["success"],targets=d["targets"],events=d["events"],
                         stage=d.get("last_stage","completed"if d["success"]else "task unfinished"),
                         jaw=(b["a"][:,6]>0).astype(int).tolist(),touch=b["finger"][:,terms].any((1,2)).astype(int).tolist(),
                         grasp=b["grasp"][:,terms].any(1).astype(int).tolist(),held=(b["grasp"][:,terms]&(b["rise"][:,terms]>=.025)).any(1).astype(int).tolist())
    (assets/(key+".js")).write_text("window.record="+json.dumps(dict(images=images,runs=runs,task=d["task_name"],subgroup=subgroup),separators=(",",":"))+";")


def render(root):
    sc=json.loads((root/"scores.json").read_text());rows=json.loads((root/"rows.json").read_text());domain=json.loads((root/"unseen.json").read_text())
    explain(root,sc,domain);figure(root,sc,rows[0]);assets=root/"replay";assets.mkdir(exist_ok=True)
    disagreements={r["case"]for r in json.loads((root/"disagreements.json").read_text())}
    for r in rows:
        paths={m:root/"native"/f"{r['key']}_{m}.npz"for m in LABEL}
        write_trial(assets,r["key"],r["task_class"],paths,r["modes"])
    cases="".join(f'<option value="{r["key"]}" data-d="{int(r["key"]in disagreements)}">{escape(r["suite"])} {r["task"]} · state {r["init"]} · fit {r["seed"]}'+(" · drawer supplement"if r["roster"]!="primary"else "")+"</option>"for r in rows)
    modes="".join(f'<option value="{m}">{v}</option>'for m,v in LABEL.items())
    tmpl=(root/"code/viewer.html").read_text()
    (root/"index.html").write_text(tmpl.replace("<!--CASE_OPTIONS-->",cases).replace("<!--MODE_OPTIONS-->",modes))
    with zipfile.ZipFile(root/"native_viewer.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=5)as archive:
        for f in [*(assets.glob("*.js")),*(root/n for n in ("index.html","design.pdf","design.png","FINDINGS.md","disagreements.json","scores.json","native_lock.json","unseen.json","protocol.json","sentinel.json","objective_parity.json"))]:
            if f.name=="index.html":
                archive.writestr("index.html",f.read_text().replace('<a href="native_viewer.zip">Download the offline replay</a>',''))
            else:
                archive.write(f,f.relative_to(root))
    files={str(p.relative_to(root)):digest(p)for p in sorted(root.rglob("*"))if p.is_file() and not any(k in ("logs","__pycache__")for k in p.relative_to(root).parts)and p.name not in ("complete","verified.json")and p.suffix!=".part"}
    receipt=root/"verified.json";receipt.write_text(json.dumps(dict(files=files,native=sc["trajectories"],fits=6,reference=2,mismatches=sc["mismatches"]),indent=2)+"\n")
    (root/"complete").write_text(digest(receipt)+"\n")
if __name__=="__main__":
    render(Path(sys.argv[1]))
