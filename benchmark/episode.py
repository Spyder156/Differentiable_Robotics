"""Make a synchronized stereo replay of the same preselected native start."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark.score import ARMS


CASE = "spatial_t00_i17"


def jpeg(frame):
    if frame.ndim==4:
        frame=np.concatenate(list(frame),axis=1)
    dst=io.BytesIO()
    Image.fromarray(frame).save(dst,format="JPEG",quality=89)
    return "data:image/jpeg;base64,"+base64.b64encode(dst.getvalue()).decode()


def load(root, family, row):
    arm,step=row["arm"],int(row["step"])
    cid=row["case_id"]
    if family=="act":
        path=root/"act/runs/held"/arm/str(step)/(cid+".npz")
    else:
        path=root/"pi/native/trials"/arm/f"step{step:06d}"/(cid+".npz")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row["raw_sha256"]:
        raise ValueError(f"Raw record missing or changed for {path}")
    with np.load(path,allow_pickle=False) as d:
        if family=="act":
            instruction=json.loads(path.with_suffix(".json").read_text())["instruction"]
            high="selected_native_rgb" in d
            frames=d["selected_native_rgb"] if high else d["film"]
            times=d["selected_native_ticks"] if high else d["film_ticks"]
            cuts=d["launch"]
        else:
            instruction=str(d["instruction"])
            high=False
            frames,times,cuts=d["photos"],d["photo_tick"],d["launch_tick"]
            extra=root/"pi/native/gallery"/arm/(CASE+".npz")
            if cid==CASE and step==2048 and extra.is_file():
                with np.load(extra,allow_pickle=False) as z:
                    if (str(z["checkpoint_sha256"])!=row["checkpoint_sha256"]
                            or str(z["raw_sha256"])!=row["raw_sha256"]):
                        raise ValueError("Gallery differs from the scored case")
                    np.testing.assert_array_equal(cuts,z["launch_tick"])
                    frames,times,high=z["rgb"],z["ticks"],True
        return dict(arm=arm,step=step,n=int(row["control_steps"]),won=int(row["success"]),
                    instruction=instruction,case=cid,
                    cuts=cuts.tolist(),ticks=times.tolist(),images=[jpeg(x) for x in frames],
                    pixels=int(frames.shape[-3]),high=high)


def build(root, files):
    data={}
    contrasts={}
    for file in files:
        if not file.exists() or file.parent.name not in ("act","pi"):
            continue
        groups={}
        with file.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["arm"] in ARMS and row["seed"]=="11":
                    case=groups.setdefault(int(row["step"]),{}).setdefault(row["case_id"],{})
                    case[row["arm"]]=row
        for step, cohort in sorted(groups.items()):
            wanted=[(CASE,data,"Preselected scene")]
            if len(cohort)==80 and all(set(group)==set(ARMS) for group in cohort.values()):
                for delta,label in [(1,"Motion gains"),(-1,"Motion loses")]:
                    ids=[cid for cid,g in sorted(cohort.items()) if
                         int(g["geometry_return"]["success"])-int(g["native_return"]["success"])==delta]
                    if ids:
                        wanted.append((ids[0],contrasts,label))
            for cid,container,label in wanted:
                group=cohort.get(cid,{})
                if set(group)!=set(ARMS):
                    continue
                if len({r["initial_sha256"] for r in group.values()})!=1:
                    raise ValueError("Cannot synchronize differing initial states")
                family=file.parent.name
                title=f"{'ACT' if family=='act' else 'π0.5'} · {step:,} updates · {label}"
                container[title]=[load(root,family,group[a]) for a in ARMS]
    for name,examples,note in [("episode",data,"Preselected bowl task, layout 17."),
                               ("contrasts",contrasts,"For each complete panel, the first registered case ID in lexical order with a gain or loss versus fixed chunks plus outcome training is shown.")]:
        if examples:
            path=root/"report"/(name+".html")
            tmp=path.with_suffix(".tmp")
            tmp.write_text(PAGE.replace("REPLAY_NOTE",note).replace("DATA_HERE",json.dumps(examples,separators=(",",":"))))
            tmp.replace(path)


PAGE="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Paired robot replay</title><style>*{box-sizing:border-box}body{margin:2rem auto;padding:0 4vw;max-width:1280px;font:16px/1.45 system-ui;background:#f6f5f0;color:#1f352c}h1{max-width:27ch;line-height:1.08;font-size:clamp(25px,4vw,44px)}small{color:#52635a}label{display:block;margin:.6em 0}select,button{font:inherit;padding:.35em .65em}input{width:min(600px,85vw)}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}article{padding:.7em;background:white}article img,canvas{width:100%;display:block}article h2{font-size:1.05em;margin:.3em 0}canvas{height:25px}a{color:#096853}@media(max-width:760px){.grid{grid-template-columns:1fr}}</style>
<a href="index.html">Benchmark results</a><h1>Pick up the black bowl between the plate and the ramekin and place it on the plate</h1>
<p>REPLAY_NOTE Each policy starts from the same registered scene. Left image is the exterior camera, right image is the wrist camera. Each vertical mark below the cameras is a real decision to issue a new action chunk.</p>
<label>Checkpoint <select id=run></select></label><button id=play>Play</button> <span id=position></span>
<label><input id=t type=range min=0 value=0 step=1 aria-label="Control index"></label><div class=grid id=cards></div>
<script>const data=DATA_HERE,names=['Native policy','Fixed chunks + outcome','Motion chunks + outcome'],sel=document.getElementById('run'),slider=document.getElementById('t'),cards=document.getElementById('cards'),play=document.getElementById('play');for(const k of Object.keys(data))sel.add(new Option(k,k));sel.selectedIndex=sel.length-1;let timer;
function show(){const v=data[sel.value],t=Number(slider.value);document.querySelector('h1').textContent=v[0].instruction;document.getElementById('position').textContent=v[0].case+' · Control '+t+' / '+slider.max;
v.forEach((r,i)=>{const a=cards.children[i],end=Math.min(t,r.n),j=r.ticks.reduce((last,k,ix)=>k<=end?ix:last,0),current=r.cuts.reduce((last,k,ix)=>k<=end?ix:last,0);a.querySelector('img').src=r.images[j];a.querySelector('p').textContent='Camera at '+r.ticks[j]+' · '+r.pixels+' px per view';a.querySelector('small').textContent=(t<r.n?'Active chunk '+(current+1)+' · opened at '+r.cuts[current]:'Episode ended · '+(r.won?'solved':'unsolved'))+' · '+r.cuts.length+' total plans';const c=a.querySelector('canvas'),x=c.getContext('2d'),scale=c.width/Number(slider.max);x.clearRect(0,0,c.width,c.height);x.fillStyle='#d7e0d8';x.fillRect(0,6,r.n*scale,12);x.fillStyle='#a8ccba';x.fillRect(r.cuts[current]*scale,6,((r.cuts[current+1]??r.n)-r.cuts[current])*scale,12);x.fillStyle='#286e57';for(const b of r.cuts)x.fillRect(b*scale,3,1,18);x.fillStyle='#a44c1c';x.fillRect(end*scale,0,2,24);});}
function reset(){clearInterval(timer);timer=null;play.textContent='Play';cards.replaceChildren();for(const n of names){const a=document.createElement('article');a.innerHTML='<h2></h2><img><p></p><canvas width=640 height=24></canvas><small></small>';a.querySelector('h2').textContent=n;a.querySelector('img').alt=n+' actual stereo observations';cards.append(a)}slider.max=Math.max(...data[sel.value].map(r=>r.n));slider.value=0;show()}
sel.onchange=reset;slider.oninput=show;play.onclick=()=>{if(timer){clearInterval(timer);timer=null;play.textContent='Play';return}if(Number(slider.value)>=Number(slider.max))slider.value=0;play.textContent='Pause';timer=setInterval(()=>{slider.value=Number(slider.value)+1;show();if(Number(slider.value)>=Number(slider.max)){clearInterval(timer);timer=null;play.textContent='Play'}},55)};reset();</script></html>"""


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    build(a.root,[a.root/"act/held.csv",a.root/"pi/held.csv"])
