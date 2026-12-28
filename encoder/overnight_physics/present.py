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
    return cases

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
    viz=dict(traces=example(root,assets),surface=material_examples(root,assets),servo=servo_example(root,assets),models=STYLES)
    sections=[]
    def put(name,desc,metrics,indices,units=""):
        sections.append(f"<section><h2>{html.escape(name)}</h2><p>{html.escape(desc)}</p>"+table(metrics,indices,units)+"</section>")
    if "native_servo" in status:put("Closed-loop image-goal reaching","144 targets across 24 instructions. Four decisions per trajectory. Native hand position and finger aperture are available only for scoring. Hit radius is 10 mm in joint distance. Intervals resample complete instructions.",status["native_servo"],[0,1,2,3])
    if "physical_forks" in status:put("Can the camera distinguish physically different endings?","Each of 40 held physical states produces the same seven alternative four- or eight-control branches. A source-trained readout receives the observed beginning and end. The displayed eight-control result withholds the final branch command from every temporal encoder.",status["physical_forks"]["8_all_clean"],[0,1,2])
    if "identity" in status:put("Which identical-shaped mug was held?","96 counterbalanced physical trials on eight fresh layouts from an earlier experiment. All eight layouts were withheld from this semantic readout.",status["identity"]["clean"],[0],"Correct object identity")
    if "contact_evidence" in status:put("Did the gripper actually acquire the object?","Evaluation uses genuine MuJoCo contact and bilateral-grasp flags on fresh instructions. A readout fitted on separate robot trajectories receives exterior camera representations and their recent change. The camera never receives hidden object pose, contacts or task labels.",status["contact_evidence"]["newtask_clean"],[0,1,2])
    if "events" in status:put("When does the expert switch its gripper command?","All ticks of complete excluded-instruction episodes were scored. Prediction is causal and sign-sensitive. A detector can match one expert transition within two native ticks.",status["events"]["unseen_clean"],[0,1,2,3])
    if "demonstrations" in status:put("Action and future camera prediction","Frozen encoders on ten excluded LIBERO-10 instructions. The motor action metric uses source-standardized controls. Forecasts may receive the proposed eight controls. Current state encoders receive only previously applied controls.",status["demonstrations"]["unseen_mixed"],[0,2,4,5,6])
    if "optics" in status:put("What a one-pixel shift does","Exactly the same camera frame is shifted by one pixel. Natural adjacent frames reflect real physical time. Their coordinate RMS and turn angles are measured in the full 17 × 32 representation.",status["optics"],[0,1,6,7])
    if "material" in status:put("Can a learned final transformer block transport a surface?","For each real starting patch, measured native depth, visible geometry and its motion identify where the same physical surface appeared eight controls later. Values below are on entirely withheld LIBERO-10 tasks. Moving patches are reported separately.",status["material"]["newtask_true_proposal"],[0,1,3,4,5])
    if "native_visual_tail" in status:put("Does the transported surface improve goal control?","The identical initial camera block was frozen or trained. The transport family was chosen only on source calibration. 48 new image targets span 24 instructions.",status["native_visual_tail"],[0,1,2,3])
    text=Path(__file__).with_name("reader.html").read_text().replace("__DATA__",json.dumps(viz,separators=(",",":"))).replace("__TABLES__","".join(sections)).replace("__STATUS__",f"{len(sections)} completed evaluation panels. Exact source and event-level receipts are stored alongside this page.")
    (root/"index.html").write_text(text);print(root/"index.html")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();run(a.root)
