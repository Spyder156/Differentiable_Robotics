"""Build an offline paper reader from measured RGB, retained camera tokens and native return receipts."""
import argparse,html,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from summarise import audit,dump,read

STYLES={"dino":"Raw DINOv2","dino_ema":"Causal EMA-DINO","original":"Original INERTIA","attention_physical":"Causal attention","displacement":"Finite displacement","observer":"Second-order observer"}
def save_image(img,folder,name):
    path=folder/(name+".webp");Image.fromarray(np.asarray(img,dtype="uint8")).save(path,quality=87)
    return "images/"+path.name

def material_examples(root,assets):
    rows=read(root/"results/material/protocol.json")["rows"];cases=[]
    for part in ("train","newtask"):
        matched=[r for r in rows if r["part"]==part and (root/"material_data"/(r["key"]+".npz")).exists()]
        if not matched:continue
        r=matched[0]
        with np.load(root/"material_data"/(r["key"]+".npz")) as d:
            rgb=d["rgb"];pairs=d["pair"];sel=np.where(pairs[:,1]-pairs[:,0]==8)[0];k=sel[len(sel)//2];s,t=pairs[k];idx={int(v):i for i,v in enumerate(d["ticks"])}
            first=Image.fromarray(rgb[idx[s]]).convert("RGB");draw=ImageDraw.Draw(first)
            v=d["valid_forward"][k];fl=(d["forward"][k].astype(float)*v[...,None]).sum(2)/np.maximum(1,v.sum(2)[...,None])
            for i in range(16):
                for j in range(16):
                    dx,dy=fl[i,j];x=14*j+7;y=14*i+7
                    if v[i,j].sum() and np.hypot(dx,dy)>.35:
                        draw.line([(x,y),(x+dx,y+dy)],fill=(245,87,19),width=2);draw.ellipse((x-1,y-1,x+1,y+1),fill=(62,250,246))
            oi=0;ot=int(d["opt_ticks"][oi]);cases.append(dict(key=r["key"],part=part,ticks=[int(s),int(t)],source=save_image(rgb[idx[s]],assets,part+"_source"),field=save_image(first,assets,part+"_flow"),target=save_image(rgb[idx[t]],assets,part+"_target"),camera=save_image(d["rgb_opt"][oi],assets,part+"_extrinsic"),before=save_image(rgb[idx[ot]],assets,part+"_base"),px=float(d["opt_px"][oi]),contact=d["contact"][[s,t]].tolist(),instruction=str(d["instruction"])))
    for item in cases:
        fld=root/"results/material"/(item["part"]+"_fields.npz")
        if not fld.exists():continue
        src=Image.open(root/item["target"]).convert("RGB");preds={}
        with np.load(fld) as f:
            for method in ("actual","frozen","image_transport","measured_transport"):
                canvas=src.copy();draw=ImageDraw.Draw(canvas);flow=f[method]
                for iy in range(16):
                    for ix in range(16):
                        vx,vy=flow[iy,ix];px=14*ix+7;py=14*iy+7
                        if f["valid"][iy,ix]>=.5 and np.hypot(vx,vy)>.5:
                            draw.line([(px,py),(px+vx,py+vy)],fill=(154,38,255) if method!="actual" else (36,255,202),width=2)
                            draw.ellipse((px-1,py-1,px+1,py+1),fill=(255,235,100))
                preds[method]=save_image(canvas,assets,item["part"]+"_backward_"+method)
        item["backward"]=preds
    return cases

def contact_example(root,assets):
    source=root.parent/"evidence";manifest=source/"manifest.jsonl"
    if not manifest.exists():return {}
    rows=[json.loads(t) for t in manifest.read_text().splitlines()];groups={}
    for r in rows:
        if r["split"]=="train" and r["mode"] in ("nominal","offset_far"):groups.setdefault(r["group"],{})[r["mode"]]=r
    for g in sorted(groups):
        group=groups[g]
        if len(group)!=2:continue
        p=[source/"data/train"/(group[k]["id"]+".npz") for k in ("nominal","offset_far")]
        if not all(f.exists() for f in p):continue
        ck=[];result={}
        for f in p:
            with np.load(f) as d:
                target=int(d["truth_target"]);ck.append((d["ticks"],d["actions"],d["truth_grasp"][:,target],d["truth_touch"][:,target].any(1)))
        if not np.array_equal(ck[0][0],ck[1][0]) or not np.array_equal(ck[0][1],ck[1][1]):continue
        if not ((ck[0][2]&~ck[1][2]).sum()>=4):continue
        ticks=np.unique(np.linspace(0,len(ck[0][0])-1,18).astype(int))
        for k,(mode,f) in enumerate(zip(("nominal","offset_far"),p)):
            with np.load(f) as d:
                rgbs=d["rgb"];result[mode]=dict(frames=[save_image(rgbs[t],assets,"paired_"+mode+str(i)) for i,t in enumerate(ticks)],grasp=ck[k][2][ticks].tolist(),touch=ck[k][3][ticks].tolist())
        return dict(group=g,ticks=ck[0][0][ticks].astype(int).tolist(),views=result)
    return {}

def example(root,assets):
    r=root/"results";out={};files=r/"display"
    if (files/"complete.json").exists():
        for row in read(files/"complete.json")["rows"]:
            with np.load(files/row["file"]) as d:
                imgs=[save_image(im,assets,row["part"]+"_f"+str(i)) for i,im in enumerate(d["rgb"])];alt=[save_image(im,assets,row["part"]+"_shift"+str(i)) for i,im in enumerate(d["rgb_shift"])]
                data={}
                for k in STYLES:
                    data[k]=dict(pc=d[k+"_pcs"].round(3).tolist(),ret=d[k+"_retained"].round(4).tolist(),bend=d[k+"_turns"].round(2).tolist(),signal=d[k+"_true_delta"].round(4).tolist(),jitter=d[k+"_nuisance_delta"].round(4).tolist(),grid=d[k+"_grid"].tolist() if k+"_grid" in d else None)
                out[row["part"]]=dict(images=imgs,twin=alt,vectors=data,task=row["task"],index=row["index"],q=d["q"].round(4).tolist())
    return out

def servo_example(root,assets):
    src=root/"results/servo";protocol=read(src/"protocol.json");c=protocol["cases"][0];name=c["key"]+"_g1";dst=src/"targets"/(name+".npz")
    if not dst.exists():return {}
    out={}
    with np.load(dst) as d:out.update(initial=save_image(d["history"][-1],assets,"servo_initial"),goal=save_image(d["target_frames"][-1],assets,"servo_goal"))
    arms={}
    for m in ["original","attention_physical","displacement","observer","hold","replay"]:
        f=src/"native_11"/(name+"_"+m+".npz")
        if not f.exists():continue
        with np.load(f) as d:
            q=d["q"];g=d["target_q"];dx=(q[-1,:3]-g[:3])*1000;dg=(q[-1,6]-q[-1,7]-g[6]+g[7])*1000
            arms[m]=dict(frames=[save_image(x,assets,"servo_"+m+str(i)) for i,x in enumerate(d["frames"])],commands=d["choices"].tolist(),mm=float(np.sqrt((dx**2).sum()+.25*dg**2)),fork=str(d["fork"])[:16])
    return dict(out,arms=arms,case=name)
def triple(x):return f'{x["mean"]:.2f} [{x["low"]:.2f}, {x["high"]:.2f}]'
def table(summary,indices,units):
    rows=summary["rows"];cols=summary["columns"] if "columns" in summary else [units]
    thead="".join("<th>"+html.escape(cols[i])+"</th>" for i in indices)
    tr=[]
    for k,v in rows.items():
        val=np.atleast_1d(v["mean"]);lo=np.atleast_1d(v["low"]);hi=np.atleast_1d(v["high"])
        tr.append("<tr><th>"+html.escape(STYLES.get(k,k.replace("_"," ")))+"</th>"+"".join(f"<td>{val[i]:.3f} <small>[{lo[i]:.3f}, {hi[i]:.3f}]</small></td>" for i in indices)+"</tr>")
    return "<div class='scroll'><table><thead><tr><th>Camera</th>"+thead+"</tr></thead><tbody>"+"".join(tr)+"</tbody></table></div>"
def run(root):
    assets=root/"images";assets.mkdir(exist_ok=True);status=audit(root);dump(root/"analysis.json",status)
    viz=dict(traces=example(root,assets),surface=material_examples(root,assets),servo=servo_example(root,assets),contact=contact_example(root,assets),models=STYLES)
    sections=[]
    def put(name,desc,metrics,indices,units=""):
        sections.append(f"<section><h2>{html.escape(name)}</h2><p>{html.escape(desc)}</p>"+table(metrics,indices,units)+"</section>")
    if "native_servo" in status:put("Closed-loop image-goal reaching","144 targets across 24 instructions. Four decisions per trajectory. The score combines hand-position error with half the aperture error in Euclidean distance. A hit is at most 10 mm. The controller receives a target photograph. Only scoring uses its native hand coordinates and aperture. Intervals resample complete instructions.",status["native_servo"],[0,1,2,3])
    if "native_replication_pooled" in status:put("Does the reach result depend on the training seed?","Four temporal cameras were trained independently with seeds 11, 22 and 33. All were deployed on the same 48 physical goals across 24 instructions. Each goal contributes one three-seed mean, paired against the same original camera trajectory. Intervals resample instructions.",status["native_replication_pooled"],[0,1,2,3])
    if "physical_forks" in status:put("Can the camera distinguish physically different endings?","Each of 40 independently held states produced seven real four- or eight-control branches. Twenty states use camera-training instructions, ten use held source instructions and ten use excluded LIBERO-10 instructions. A source-trained readout sees the beginning and end. Every temporal encoder withholds the final branch command in this eight-control comparison. The released DINOv2 and pretrained v1c controls use the same spatial partition and projected width.",status["physical_forks"]["8_all_clean"],[0,1,2])
    if "identity" in status:put("Which identical-shaped mug was held?","The 120 labelled source prefixes contain 60 white-mug and 60 red-mug examples, with no empty-gripper examples. All camera variants classified 64/64 held mugs correctly and missed all 32 empty hands in the 96-trial earlier physical test. The three-class result therefore measures a missing source class as well as visual information.",status["identity"]["clean"],[0],"Correct object identity")
    if "contact_evidence" in status:put("Did the gripper actually acquire the object?","Evaluation uses genuine MuJoCo contact and bilateral-grasp flags for any observed object on fresh instructions. The encoders were frozen first. The contact readout then trained on 580 trajectories from 11 instructions, including seven LIBERO-10 instructions. It receives exterior representations and their recent change. The four disjoint evaluation instructions contribute 200 trajectories in 40 physically matched groups. The camera never receives hidden object pose, contacts or task labels.",status["contact_evidence"]["newtask_clean"],[0,1,2])
    if "events" in status:put("When does the expert switch its gripper command?","All ticks of complete excluded-instruction episodes were scored. Prediction is causal and sign-sensitive. A detector can match one expert transition within two demonstration samples (0.2 seconds on the archived timebase).",status["events"]["unseen_clean"],[0,1,2,3])
    if "demonstrations" in status:put("Action and future camera prediction","Frozen encoders on ten excluded LIBERO-10 instructions. The motor action metric uses source-standardized controls. Forecasts may receive the proposed eight controls. Current state encoders receive only previously applied controls.",status["demonstrations"]["unseen_mixed"],[0,2,4,5,6])
    if "optics" in status:put("What a one-pixel shift does","Exactly the same camera frame is shifted by one pixel. Natural adjacent frames reflect real physical time. Their coordinate RMS and turn angles are measured in the full 17 × 32 representation.",status["optics"],[0,1,6,7])
    if "material" in status:put("Can a learned final transformer block transport a surface?","For each real starting patch, measured native depth, visible geometry and its motion identify where the same physical surface appeared eight controls later. Values below are on entirely withheld LIBERO-10 tasks. Moving patches are reported separately.",status["material"]["newtask_true_proposal"],[0,1,3,4,5])
    if "native_visual_tail" in status:put("Does the transported surface improve goal control?","The identical initial camera block was frozen or trained. The transport family was chosen only on source calibration. 48 new image targets span 24 instructions.",status["native_visual_tail"],[0,1,2,3])
    if "product" in status:put("Can the camera preserve appearance and add a physical innovation?","48 newly registered native starts across 24 instructions. The first 32 coordinates per region are exactly the original camera for every variant. The independent reach readout was fitted only on cardinal source actions. Held-out diagonal and coupled grip-plus-translation controls are evaluated by measured hand and aperture errors.",status["product"]["8_clean"],[0,1,2,3,4])
    if "world_forks" in status:put("Choosing a command by predicting its visual effect","Seven alternative actual branch endings were measured from each of 40 held starting states. The forward model sees the current observation, hypothetical command and duration. The desired endpoint is provided as a picture.",status["world_forks"]["8"],[0,1])
    if "world_planning" in status:
        world=status["world_planning"];delta=world["deltas"]["attention_motion"]
        explanation=f"The mean planner assumes an average motor effect. The motion planner predicts each command’s hand and finger changes. The image planner predicts its visual change. On 48 fresh targets, ordinary attention with a physical-effect forecast changed endpoint error by {delta['mean'][0]:+.2f} mm [{delta['low'][0]:+.2f}, {delta['high'][0]:+.2f}] against the registered mean-effect reference. All arms receive the same goal photograph and execute four successive choices."
        put("Can a learned forward model control the hand?",explanation,world,[0,1,2,3])
    if "native_visual_tail_with_measured" in status:put("The physically supervised field in the closed loop","The measured-field model improved held-out field prediction. This separately registered follow-up deployed that particular checkpoint alongside the source-selected one on the identical 48 native camera targets.",status["native_visual_tail_with_measured"],[0,1])
    if "fresh_material_attribution" in status:put("Did updating the camera itself improve physical transport?","Fresh confirmation on 52 trajectories across 26 instructions. Both measured-field models receive identical true-surface supervision and the same training and source-selection budget. One keeps the original INERTIA camera frozen while learning the prediction head. The other also updates the actual final camera block. Realized field labels only score these cases.",status["fresh_material_attribution"]["all"],[0,1,2,3])
    if "advance_events" in status:put("Advance notice of a gripper switch","A prediction must occur at or up to two demonstration samples before the expert change. The phase null preserves the detector’s signed counts and spacing by rotating its predictions within an episode. The previous-switch control observes an actual command change one sample late.",status["advance_events"]["advance_two"],[0,1,2,3,4])
    if "recorded_demo_time" in status:put("Timing correction in the recorded demonstrations","The archive explicitly stores 10 frames per second. All 100 inspected timestamp columns confirm 0.1-second intervals; the actual source simulator dwell remains unknown. Native simulation runs at 20 controls per second. This matched retraining changes only the historical-sample time interpretation. The illustration below reports the finite-displacement camera.",status["recorded_demo_time"]["displacement"],[0,1,2,3,4])
    if "recorded_clock_crossover" in status:put("Does the same trained camera respond to the timestamp?","Fit and inference conventions are crossed on identical frames and actions from 379 demonstrations across ten excluded instructions. Each row averages three finite-displacement camera seeds. Nominal assumes 0.05 seconds per archived frame and recorded uses its 0.10-second timestamp.",status["recorded_clock_crossover"]["displacement"],[0,1,2,3,4])
    if "recorded_native_clock" in status:put("Does the recorded timebase transfer to physical control?","Paired seed11 controllers receive identical 20Hz physical input during deployment. The training timebase differs only for archived demonstrations. The 24 native image goals use fresh initialization 45.",status["recorded_native_clock"],[0,1,2,3])
    findings=[]
    if "physical_forks" in status:
        z=status["physical_forks"]["8_all_clean"];base=z["rows"]["original"]["mean"];raw=z["rows"]["DINO"]["mean"];df=z["deltas"]["DINO"]
        findings.append(f"Original INERTIA identifies {100*base[0]:.1f}% of seven possible native arms or jaw movements, versus {100*raw[0]:.1f}% for released DINOv2. The paired gain spans {-100*df['high'][0]:.1f} to {-100*df['low'][0]:.1f} percentage points across 20 instructions. Hand displacement error is {base[1]:.2f} versus {raw[1]:.2f} mm.")
        dy=z["deltas"]["displacement"];findings.append(f"The finite-displacement camera lowers measured jaw error by {-dy['mean'][2]:.2f} mm relative to original INERTIA. Its hand error changes by {dy['mean'][1]:+.2f} mm. The two physical quantities respond differently to learning.")
    if "demonstrations" in status:
        d=status["demonstrations"];acc=d["unseen_mixed"]["rows"]["displacement"]["mean"][2];no=d["unseen_mixed_no_action"]["rows"]["displacement"]["mean"][2];findings.append(f"Across ten excluded demonstration tasks, gripper command-sign accuracy for finite displacement is {100*acc:.1f}% with command history and {100*no:.1f}% when past applied commands are withheld. Timing and physical-contact tests below assess different capabilities.")
    if "material" in status:
        d=status["material"]["newtask_true_proposal"]["rows"];a=d["measured_transport"]["mean"];b=d["frozen"]["mean"]
        findings.append(f"Training the camera with measured material trajectories improves moving-surface prediction from {b[0]:.2f} to {a[0]:.2f} pixels over eight controls. Predicting the original future visual coordinates becomes less accurate on the same scenes (R² {b[3]:.2f} to {a[3]:.2f}).")
    if "native_servo" in status:
        n=status["native_servo"];b=n["rows"]["original"]["mean"];g=n["rows"]["displacement"]["mean"];v=n["deltas"]["displacement"]
        findings.append(f"Closed-loop image reaching ends {g[0]:.2f} mm from the goal using finite displacement and {b[0]:.2f} mm using original INERTIA. The paired change is {v['mean'][0]:+.2f} mm, with an instruction-level interval of {v['low'][0]:+.2f} to {v['high'][0]:+.2f} mm.")
    if "product" in status:
        n=status["product"]["8_clean"];g=n["deltas"]["literal"]
        findings.append(f"Keeping original appearance and appending the observed finite difference raises seven-way accuracy by {100*g['mean'][0]:.1f} percentage points [{100*g['low'][0]:.1f}, {100*g['high'][0]:.1f}] and lowers jaw error by {-g['mean'][2]:.2f} mm in 48 independently registered starts. The learned prediction-error channel had a smaller effect. These are physical branch readouts; the paired closed-loop result above tests control.")
    if "fresh_material_attribution" in status:
        d=status["fresh_material_attribution"]["all"];a=d["rows"]["frozen_measured"]["mean"];b=d["rows"]["measured_transport"]["mean"];v=d["deltas"]["measured_transport"]
        findings.append(f"At identical physical-field supervision, the trainable final camera block reduces moving-region error from {a[0]:.2f} to {b[0]:.2f} px on 52 fresh recordings spanning 26 instructions. The paired change is {v['mean'][0]:+.2f} px [{v['low'][0]:+.2f}, {v['high'][0]:+.2f}]. Static-region error rises {v['mean'][2]:.2f} px.")
    finding_html="<section><h2>What the measurements show</h2><ul>"+"".join("<li>"+html.escape(v)+"</li>" for v in findings)+"</ul></section>" if findings else ""
    text=Path(__file__).with_name("reader.html").read_text().replace("__DATA__",json.dumps(viz,separators=(",",":"))).replace("__FINDINGS__",finding_html).replace("__TABLES__","".join(sections)).replace("__STATUS__",f"{len(sections)} completed evaluation panels. Exact source and event-level receipts are stored alongside this page.")
    (root/"index.html").write_text(text);print(root/"index.html")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();run(a.root)
