"""Assemble a shareable browser-only packet joining the measured lift, transfer and post-lift follow-up."""
import argparse,base64,hashlib,io,json,shutil,zipfile
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def get(p):return json.loads(p.read_text())

def thumb(im):
    f=io.BytesIO();Image.fromarray(im).save(f,format="JPEG",quality=90)
    return 'data:image/jpeg;base64,'+base64.b64encode(f.getvalue()).decode()

def near(src,t):
    return src["rgb"][int(np.argmin(abs(src["frames"]-t)))]

def build(base):
    dest=base/"continuity_transfer";dest.mkdir(exist_ok=True)
    PO=base/"continuity_pose";RE=base/"continuity_reference";SH=base/"continuity_shift";PX=SH/"pixel_audit"
    spec={
      "pose":(PO,["index.html","protocol.json","calibration.json","results.json","verified.json","handoff.html","handoff.json"]),
      "reference":(RE,["index.html","protocol.json","validation.json","results.json","verified.json","closure.json","browser_check.json"]),
      "shift":(SH,["index.html","protocol.json","calibration.json","results.json","verified.json","closure.json","browser_check.json","goals.html","goal_details.json"]),
      "matches":(PX,["index.html","audit.json","verified.json"])}
    for label,(src,files) in spec.items():
        out=dest/label;out.mkdir(exist_ok=True)
        for f in files:shutil.copyfile(src/f,out/f)
    with np.load(PO/"native/10_2_40_pose.npz") as f:
        tar=int(f["terminals"][0]);ticks=np.flatnonzero(f["grasp"][:,tar]&(f["rise"][:,tar]>=.025));one=thumb(near(f,int(ticks[0])))
    with np.load(RE/"native/10_5_23_visual.npz") as f:two=thumb(f["rgb"][-1])
    with np.load(SH/"native/10_2_29_visual_plus.npz") as f:three=thumb(f["rgb"][-1])
    with np.load(PX/"spatial_8_29_plus.npz") as f:
        im=f["rgb"].copy();lbl=f["labels"].tolist();actual=f["index"]==lbl.index("akita_black_bowl_1");wrong=f["index"]==lbl.index("akita_black_bowl_2")
        im[actual&~binary_erosion(actual,iterations=2)]=[31,239,172];im[wrong&~binary_erosion(wrong,iterations=2)]=[255,191,31];four=thumb(im)
    d=get(SH/"results.json");reg=get(RE/"results.json");pose=get(PO/"results.json")
    moved=[d["groups"]["all/moved/"+m] for m in ("parent","replay","unshifted","visual")]
    def cells(title,gs):
        return "<tr><th>"+title+"</th>"+"".join("<td>"+str(x)+"</td>" for x in gs)+"</tr>"
    table="<table><thead><tr><th>Target moved 55 mm</th><th>Original ACT</th><th>Exact action replay</th><th>Robot feedback, zero image shift</th><th>Robot feedback, RGB shift</th></tr></thead><tbody>"
    for key,title in (("lift","True target lifts"),("place","Individual placements"),("goal","Complete instructions")):
        table+=cells(title,[str(x[key])+" / "+str(x["n"]) for x in moved])
    table+="</tbody></table>"
    docs=[("pose","index.html",one,"Can a correct grasp pose rescue the ACT?","Five of six held-out starts produced a verified held lift when supplied the true target pose and a successful example. All five were still holding the object at handoff. None completed placement."),
          ("reference","index.html",two,"Can one image move the demonstrated wrist path?","With one annotated same-instruction demonstration, the acting policy estimated a displacement from the fresh camera. On ordinary starts it completed 16/18 tasks, including 6/8 from instructions held out of ACT training. Exact reference replay also completed 6/8 in that subgroup."),
          ("shift","index.html",three,"What happens when the target moves by 55 mm?","The six-axis controller and gripper timing matched the zero-shift arm. RGB added 11 target lifts and eight net full solves across 18 moves. On the eight held-out long layouts it added five lifts; the two controllers each completed two full instructions."),
          ("matches","index.html",four,"Which object did the camera match?","Native label renderings identify the failures. The model chose the wrong black bowl in two new layouts. Its largest ordinary-test book error landed predominantly on the desk caddy. Green outlines the intended bowl here; gold marks the distractor.")]
    cs=''.join('<a class="card" href="'+folder+'/'+file+'"><img src="'+im+'"><div><h2>'+escape(n)+'</h2><p>'+escape(txt)+'</p></div></a>' for folder,file,im,n,txt in docs)
    body='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Where a robot loses the grasp</title><style>body{max-width:1050px;margin:3rem auto;padding:0 1rem;color:#1f3738;background:#f8f8f5;font:17px/1.55 system-ui}h1{font:clamp(2.6rem,7vw,4.4rem)/1.02 Georgia,serif;max-width:850px;margin-bottom:.8rem}h2{line-height:1.15}.grid{display:grid;gap:1rem;margin:2rem 0}.card{display:grid;grid-template-columns:minmax(90px,180px) 1fr;background:#fff;padding:12px;border:1px solid #c5d3cb;align-items:center;text-decoration:none;color:inherit;gap:1.1rem}.card img{width:100%;image-rendering:auto}.card h2{font:700 1.3rem/1.15 system-ui;margin:0}.card:hover,.card:focus{border-color:#216c50}.card p{margin:.65rem 0}a{color:#195f49}th,td{padding:.6rem;border-bottom:1px solid #bdcec5;text-align:left}table{border-collapse:collapse;font-size:15px;width:100%}thead{background:#e5ede7}@media(max-width:650px){.card{grid-template-columns:92px 1fr}.card p{font-size:.9rem}th,td{padding:.2rem;font-size:.77rem}}</style></head><body><h1>Where a robot loses the grasp</h1><p>What does the policy need to do differently when the same object is a few centimetres away from its demonstrated position? Three native LIBERO experiments separate acquisition, placement and complete task success. Each includes camera footage and independently matched controls.</p>'''+table+'<div class="grid">'+cs+'''</div><h2>What happens after a successful lift?</h2><p>In the displaced held-out tasks, the camera-guided reference placed both bowls and both mugs correctly, but never closed the drawer or microwave. Both books were lifted but missed their required compartment. Both moka pots met the stove and placement requirements. <a href="shift/goals.html">Inspect every official goal clause and frame sequence.</a></p><p>When the privileged reference grasp returned control to the original ACT, each of the five lifted objects was eventually lost. <a href="pose/handoff.html">Watch all five handoffs.</a></p><h2>What these experiments establish</h2><p>They isolate target localization and ordered wrist motion as causal contributors to physical acquisition in these scenes. The camera method receives an annotated successful demonstration of each instruction, including the initial object silhouette and the demonstrated acquisition interval. Its one-shot image match and control law are hand-designed. These experiments test mechanisms that a trained visual token could learn, and do not establish a task-success benefit for a learned action tokenizer.</p><p><a href="sources.json">Archive locations, fingerprints, exact cohorts and source provenance</a></p></body></html>'''
    (dest/"index.html").write_text(body)
    archives=[PO/"native-pose-study.zip",RE/"reference-study.zip",SH/"signed-reference-study.zip",PX/"named-matches.zip"]
    srcs=dict(native_pose=44,native_ordinary_reference=72,native_signed_reference=108,independent_initial_images=63,
              raw_archives=[dict(location=str(f),sha256=sha(f)) for f in archives],
              same_reference_moved_net_goal=8,scope="One fixed ACT seed; nine distinct same-task references with source-only annotations; two directions per task on one held-out stress initialization, two ordinary held-out starts per task.")
    (dest/"sources.json").write_text(json.dumps(srcs,indent=2)+"\n")
    pack=dest/"camera-readers.zip"
    with zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(dest.rglob("*")):
            if f.is_file() and f not in (pack,dest/"verified.json"):z.write(f,f.relative_to(dest))
    with zipfile.ZipFile(pack) as z:assert z.testzip() is None
    (dest/"verified.json").write_text(json.dumps(dict(bundle=sha(pack),sources=sha(dest/"sources.json"),reader=sha(dest/"index.html")),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);build(p.parse_args().archive)
