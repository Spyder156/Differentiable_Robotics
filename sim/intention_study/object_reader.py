"""Plot the archived object-at-identical-arm-pose experiment and its paired photographs."""
import argparse
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def jpeg(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def reader(root):
    study = json.loads((root/"scores.json").read_text())
    selected = study["models"]["intention_11_5400"]["rows"]
    data=[]
    for row in sorted(selected,key=lambda r:(r["task"], r["case"])):
        with np.load(root/(row["case"]+".npz")) as z:
            photos = [[jpeg(view) for view in z[key]] for key in ("held","left_behind")]
        data.append(dict(id=row["case"],task=row["task"],object=row["object"],tick=row["tick"],age=row["age"],
                         held=photos[0],left=photos[1],changes=row["diffs"]))
    assert len(data)==study["qualified"]
    fig, axes=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    for ax,metric,label in zip(axes,("turn_distance","arm_mae"),("Change in 96D turn","Mean absolute arm command change")):
        x=np.array([r["diffs"]["shift"][metric] for r in selected])
        y=np.array([r["diffs"]["left"][metric] for r in selected])
        lim=1.06*max(x.max(),y.max(),1e-6)
        ax.plot([0,lim],[0,lim],"--",color="#78817d",lw=1)
        ax.scatter(x,y,s=25,facecolor="#1b6b70",alpha=.75,edgecolors="white",linewidths=.4)
        ax.set(xlim=(0,lim),ylim=(0,lim),xlabel="One-pixel camera shift",ylabel="Object returned to initial pose",title=label,aspect="equal")
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"Visual evidence at the same arm pose   ·   {len(selected)} paired scenes")
    fig.savefig(root/"sensitivity.png",dpi=170,bbox_inches="tight");plt.close(fig)
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Object evidence during a chunk</title>
<style>*{box-sizing:border-box}body{font:17px/1.5 system-ui;color:#142e32;background:#f6f7f4;margin:0}main{max-width:1100px;margin:auto;padding:24px}h1{font:600 clamp(34px,5vw,58px)/1.03 Georgia;margin:.4em 0}h2{font:600 25px Georgia}label,figcaption{display:block;font-weight:600}select{max-width:100%;padding:8px}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:7px;text-align:left;border-bottom:1px solid #b8c7c3}figure{margin:0}#views{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:14px 0}img{width:100%;height:auto}canvas{width:100%;height:130px;background:#fff}small{display:block;color:#395253}@media(max-width:700px){#views{grid-template-columns:1fr 1fr}main{padding:12px}}</style>
<main><h1>What changes when the object stays behind?</h1><p>A frozen parent motor produced each physical grasp. At a mid-chunk lift we rendered both cameras twice, moving only the grasped object back to its initial pose for the second image. The robot pose, instruction, preceding observations, active intention and command index were held fixed. This intervention measures a camera response. It did not execute a recovery.</p>
<p id="roster"></p><label for="case">Recorded lift</label><select id="case"></select><p id="detail"></p>
<div id="views"></div><table><thead><tr><th>Input change</th><th>Turn distance</th><th>Arm command change</th><th>Gripper switch</th></tr></thead><tbody id="scores"></tbody></table>
<h2>Change in the signed turn vector</h2><canvas id="turn" width="1050" height="130"></canvas><small>All 96 coordinates of the turn difference between the object positions. The center line is zero. Vertical scale adjusts to the selected pair.</small>
<h2>Across all recorded lifts</h2><img src="sensitivity.png" alt="Each point compares an object-position change and a one-pixel camera shift for the same physical episode"><small>Every point is one paired scene. Above the diagonal the moved object produced a larger response. The arm metric averages absolute differences across six physical command coordinates. The jointly trained command-queue readout kept its command identical for every pair.</small></main>
<script id="payload" type="application/json">DATA_PAYLOAD</script><script>
const dataset=JSON.parse(document.getElementById('payload').textContent),rows=dataset.data;
const el=id=>document.getElementById(id);el('roster').textContent=rows.length+' of '+dataset.enrolled+' fixed starts produced an eligible lifted object. The other starts remain in the enrollment count. Model shown: seed 11 after 5,400 updates.';
for(const [i,r] of rows.entries()){el('case').add(new Option(r.task+' · '+r.id,i))}
function show(){const r=rows[Number(el('case').value)];el('detail').textContent='Object: '+r.object+' · control '+r.tick+' · '+r.age+' controls since the plan opened.';el('views').replaceChildren();for(const [a,k] of [['Held · exterior',r.held[0]],['Held · wrist',r.held[1]],['Left behind · exterior',r.left[0]],['Left behind · wrist',r.left[1]]]){const f=document.createElement('figure'),c=document.createElement('figcaption'),p=new Image();c.textContent=a;p.src=k;p.alt=a;f.append(c,p);el('views').append(f)}
el('scores').replaceChildren();for(const [k,title] of [['left','Object moved'],['shift','One-pixel camera shift'],['sham','Restored original pose']]){const d=r.changes[k],tr=document.createElement('tr');for(const v of [title,d.turn_distance.toFixed(4),d.arm_mae.toFixed(5),d.jaw_changed?'Yes':'No']){const cell=document.createElement('td');cell.textContent=v;tr.append(cell)}el('scores').append(tr)}
const v=r.changes.left.turn_delta,cv=el('turn'),ctx=cv.getContext('2d'),m=Math.max(1e-9,...v.map(Math.abs));ctx.clearRect(0,0,cv.width,cv.height);ctx.fillStyle='#9ba7a6';ctx.fillRect(0,64,cv.width,1);v.forEach((x,i)=>{const h=58*x/m;ctx.fillStyle=h>=0?'#196d71':'#b85037';ctx.fillRect(i*cv.width/96,65-h,cv.width/96-2,h)})}
el('case').onchange=show;show();</script></html>"""
    if root.name=="mug_evidence":
        page=page.replace("A frozen parent motor produced each physical grasp.", "Previously recorded stock π0.5 commands drove a fresh physical simulation. The new mixer observed those movements. The panel includes all twelve registered mug-task tapes.")
    payload=json.dumps(dict(enrolled=study["enrolled"],data=data),separators=(",",":")).replace("</","<\\/")
    tmp=root/"reader.part";tmp.write_text(page.replace("DATA_PAYLOAD",payload));tmp.replace(root/"index.html")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    reader(p.parse_args().root)
