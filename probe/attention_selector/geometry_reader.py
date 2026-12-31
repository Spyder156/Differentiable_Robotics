"""Render measured visual paths for all source-validation windows in a common source-fit basis."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import path_change
from protocol import BASE,OUT
from data import read

CAL=Path("/media/raghav/HardDrive1/ActionTokenisation/care_study/motor/foundation/calibration")
COLORS=("#17676a","#cc7841","#64538b")

def url(images):
    canvas=Image.fromarray(np.vstack([np.hstack(list(images[:,v])) for v in range(2)]))
    b=io.BytesIO();canvas.save(b,"WEBP",lossless=True,method=3)
    return "data:image/webp;base64,"+base64.b64encode(b.getvalue()).decode()

def render():
    source=OUT/"imitation";report=read(source/"complete.json")["splits"]["validation"]
    with np.load(source/"train_source.npz") as t:
        points=np.concatenate([t[k].reshape(-1,96) for k in ("relative","static","common")])
        center=points.mean(0);_,s,v=np.linalg.svd(points-center,full_matrices=False)
    basis=v[:2].T;pct=float(100*(s[:2]**2).sum()/(s**2).sum())
    files={p.stem.split('_')[-1]:p for p in (source/"arrival").glob("validation_*.npz")}
    names=read(BASE/"goal_fit/two_11.json")["sentences"];rows=[]
    with np.load(source/"validation_source.npz") as val:
        for i,key in enumerate(val["ids"]):
            eid,tick=str(key).split("_");p=files[eid];task=int(p.stem.split("_")[1])
            with np.load(p) as a,np.load(CAL/p.name) as c:
                ix=int(np.flatnonzero(c["ticks"]==int(tick))[0]);images=np.concatenate([c["rgb"][ix],a["arrival_rgb"][ix]],axis=0)
            paths=[val[k][i] for k in ("relative","static","common")]
            field={k:float(np.linalg.norm(path_change(z))) for k,z in zip(("relative","static","common"),paths)}
            rows.append(dict(id=str(key),tick=int(tick)+4,instruction=names[task],image=url(images),
                paths=[((z-center)@basis).round(5).tolist() for z in paths],
                held_common=((val["static"][i,-1]-center)@basis).round(5).tolist(),angles=field))
    doc="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Observed motion and temporal positions</title>
<style>body{max-width:1020px;margin:38px auto;padding:0 20px 70px;font:17px/1.55 system-ui;color:#1a383b;background:#fafaf6}h1,h2{font-family:Georgia,serif;line-height:1.13}h1{font-size:clamp(34px,5vw,60px);max-width:900px}.box{padding:16px;border:1px solid #c4cec7;background:white}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}img,svg{width:100%}label{display:block;margin:14px 0}select{max-width:98%;font:inherit}td,th{padding:5px 12px;text-align:left}small{color:#4b6564}@media(max-width:740px){.two{grid-template-columns:1fr}}</style>
<a href="index.html">Attention selection study</a><h1>The encoder turns when the camera holds still</h1>
<p>We measured how three chronological camera embeddings bend. When the same exterior and wrist images fill every time slot, learned slot positions and the attention context can still move the embedding. Re-encoding each point at the same last position lets us test whether the bend depends on changing visual evidence.</p><p><b>132 source-validation windows.</b> The median turn length was 1.58 for the original moving images and 1.75 when the identical final pair was repeated. On the common final position it was 1.27 on moving images and zero on every repeated-image window. A turn length of zero means the two unit tangents agree; two means they reverse.</p>
<label>Recorded demonstration and issue tick <select id="pick"></select></label><h2 id="goal"></h2><div class="two"><div class="box"><b>Five measured stereo pairs</b><img id="photo"><small>Exterior above, wrist below. Left to right ends at the decision, four controls after the original plan. The stationary control repeats the rightmost pair.</small></div><div class="box"><b>Same camera encoder, same instruction</b><svg id="plot" viewBox="0 0 400 235"></svg><small>All points share two source-fitted PCA axes (VARIANCE% of pooled point variance). The table uses all 96 coordinates. Markers run from old to new.</small></div></div>
<table><thead><tr><th>Visual path</th><th>Full turn length</th></tr></thead><tbody id="stats"></tbody></table><p>Each common-position point uses three genuine observed camera pairs ending at that instant. This changes the representation of time and the amount of earlier context. The raw static-versus-moving test leaves the instruction, motor, camera encoder and robot state fixed.</p>
<script>const rows=DATA;const colors=['#17676a','#cc7841','#64538b'];const labels=['Three slots · changing image','Three slots · repeated image','Shared last slot · changing image','Shared last slot · repeated image'];const get=k=>document.getElementById(k);rows.forEach((r,i)=>get('pick').add(new Option(r.id,i)));
function render(){const r=rows[+get('pick').value];get('goal').textContent=r.instruction+' · decision '+r.tick;get('photo').src=r.image;let all=r.paths.flat().concat([r.held_common]);let xx=all.map(p=>p[0]),yy=all.map(p=>p[1]);let x0=Math.min(...xx),x1=Math.max(...xx),y0=Math.min(...yy),y1=Math.max(...yy);let scale=Math.min(340/(x1-x0||1),170/(y1-y0||1));let fx=p=>[200+(p[0]-(x1+x0)/2)*scale,116-(p[1]-(y1+y0)/2)*scale];let svg='';r.paths.forEach((p,k)=>{const pts=p.map(fx);svg+='<polyline points="'+pts.map(t=>t.join(',')).join(' ')+'" fill="none" stroke="'+colors[k]+'" stroke-width="2.5"/>';pts.forEach((v,i)=>{svg+='<circle cx="'+v[0]+'" cy="'+v[1]+'" r="'+(2.5+i*1.6)+'" fill="'+colors[k]+'"/>'})});let u=fx(r.held_common);svg+='<circle cx="'+u[0]+'" cy="'+u[1]+'" r="8" fill="none" stroke="#1c3339" stroke-dasharray="2 2"/>';get('plot').innerHTML=svg;const vals=[r.angles.relative,r.angles.static,r.angles.common,0];get('stats').innerHTML=labels.map((l,i)=>'<tr><td style="color:'+(colors[i]||'#1c3339')+'">'+l+'</td><td>'+vals[i].toFixed(3)+'</td></tr>').join('')}get('pick').onchange=render;render();</script>"""
    (OUT/"time_geometry.html").write_text(doc.replace("VARIANCE",f"{pct:.1f}").replace("DATA",json.dumps(rows,separators=(",",":"))))
    with np.load(source/"validation_source.npz") as val:
        values=[np.linalg.norm(path_change(val[k]),axis=1) for k in ("relative","static","common")]
        values.append(val["common_static_bend"])
    fig,ax=plt.subplots(figsize=(7.6,3.8),layout="constrained")
    for i,(vals,color) in enumerate(zip(values,(*COLORS,"#444d4e"))):
        jitter=np.random.default_rng(11).uniform(-.12,.12,len(vals))
        ax.scatter(np.full(len(vals),i)+jitter,vals,s=6,alpha=.32,color=color,rasterized=False)
        ax.plot([i-.18,i+.18],[np.median(vals)]*2,lw=3,color=color)
    ax.set(xticks=list(range(4)),xticklabels=["Moving\nrelative slots","Repeated\nrelative slots","Moving\nshared last slot","Repeated\nshared last slot"],
           ylabel="Full 96D turn length",ylim=(-.09,2.08),title="Identical images still bend across learned time slots")
    ax.spines[["top","right"]].set_visible(False)
    for extension in ("png","pdf"):fig.savefig(OUT/("slot-geometry."+extension),dpi=180)
    plt.close(fig)

if __name__=="__main__":render()
