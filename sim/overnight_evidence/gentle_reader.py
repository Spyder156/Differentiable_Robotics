"""Browse all prospective matched outcomes with true synchronized cameras and no sample selection."""
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gentle_physics import G


def build():
    dest=G/"reader";imgs=dest/"frames";imgs.mkdir(parents=True,exist_ok=True)
    inventory=json.loads((G/"physics_inventory.json").read_text())["episodes"]
    labels={r["id"]:r for r in inventory}
    priors=json.loads((G/"frozen_observers.json").read_text())["outputs"]
    groups=collections.defaultdict(list)
    for r in inventory:groups[r["group"]].append(r)
    index=[]
    modes=["nominal","sham","grip_selected","retention_selected"]
    for group,rows in sorted(groups.items()):
        rr={r["mode"]:r for r in rows};sheets=[];doc=[]
        for mode in modes:
            r=rr[mode];uid=r["id"]
            with np.load(G/"data"/r["split"]/(uid+".npz")) as f:
                t=f["ticks"];q=[int(f["ref_close"]),int(f["ref_lift"]),int(f["decision"]),int(f["retention_tick"])]
                fields=[("close",q[0]),("lift",q[1]),("decision",q[2]),("retention",q[3])]
                plane=np.full((128,1024,3),222,np.uint8);actual=[]
                for j,(key,tick) in enumerate(fields):
                    usable=tick in t;actual.append(tick if usable else None)
                    if usable:
                        n=int(np.searchsorted(t,tick));plane[:,j*256:j*256+128]=f["rgb"][n];plane[:,j*256+128:(j+1)*256]=f["wrist"][n]
                sheets.append(plane);sc=priors[uid]
                doc.append(dict(mode=mode,acquired=r["held_by_decision"],retained=r["held_at_retention"],eligible=r["retention_eligible"],
                                before=r["held_before_pulse"],xy_acq=r["max_xy_to_decision_mm"],xy_ret=r["max_xy_to_retention_mm"],
                                acq_score=sc.get("decision",{}).get("prefix_all",[None])[0],ret_score=sc.get("retention",{}).get("prefix_all",[None,None,None])[2],ticks=actual))
                instruction=str(f["language"])
        out=imgs/(group+".webp");Image.fromarray(np.concatenate(sheets)).save(out,quality=85,method=2)
        r=rows[0];index.append(dict(group=group,target=r["target"],instruction=instruction,split=r["split"],init=r["init"],modes=doc,
              changed_a=doc[0]["acquired"]!=doc[2]["acquired"],changed_r=doc[0]["eligible"] and doc[3]["eligible"] and doc[0]["retained"]!=doc[3]["retained"]))
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Matched native grasp episodes</title>
<style>*{box-sizing:border-box}body{font:16px/1.55 system-ui;color:#20372c;background:#f8f8f1;margin:0}main{max-width:1110px;margin:auto;padding:26px 20px}h1{line-height:1.1;letter-spacing:-.03em;font-size:clamp(27px,5vw,46px)}a{color:#216b52}select{font:inherit;max-width:100%;border:1px solid #b2c3b6;padding:5px;background:white}label{display:inline-block;margin:0 9px 9px 0}canvas{width:100%;height:auto;display:block;background:#dae5db}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px;border-bottom:1px solid #bccabd}button{cursor:pointer;padding:5px 10px}small{color:#465c50}.scroll{overflow-x:auto}</style>
<main><a href="../index.html">Bounded-contact results</a><h1>Inspect the same reach under four contact conditions</h1>
<p>Each entry contains one native start and one target phase. Multiple targets can share the same native start. Compare actual exterior and wrist images at the source closure, lift, original acquisition decision and the last closed-jaw retention landmark. Gray tiles denote an unavailable observation.</p>
<p><label>Subset <select id="subset"><option value="all">All matched target phases</option><option value="newtask">Held-out instructions</option><option value="newlayout">Familiar instructions</option><option value="changed_a">Acquisition changed</option><option value="changed_r">Retention changed after a confirmed hold</option></select></label>
<label>Start <select id="choice"></select></label></p><h2 id="title"></h2>
<p><label>First row <select id="first"></select></label><label>Second row <select id="second"></select></label>
<label>Observation <select id="step"><option>Closure</option><option>Lift</option><option selected>Acquisition decision</option><option>Retention landmark</option></select></label></p>
<canvas id="view" width="512" height="512"></canvas><small>Exterior on the left, wrist on the right. Rows match the selected contact conditions.</small>
<div class="scroll"><table><thead><tr><th>Condition</th><th>Acquired</th><th>Preheld</th><th>Retention opportunity</th><th>Retained</th><th>Peak XY change at acquisition / retention</th><th>Observer acquisition / hold</th></tr></thead><tbody id="body"></tbody></table></div><p><a href="../summary.json">All outcomes and grouped uncertainty</a></p></main>
<script>const rows=RECORDS;const el=id=>document.getElementById(id);const mods=['nominal','sham','grip_selected','retention_selected'];const pretty=['Original','Sham','Grip friction','Post-lift load'];for(const id of ['first','second'])for(let i=0;i<mods.length;i++)el(id).add(new Option(pretty[i],i));el('second').value=2;let active,im=new Image();const yn=x=>x?'yes':'no', fixed=x=>x==null?'—':x.toFixed(1), pc=x=>x==null?'—':Math.round(x*100)+'%';function filter(){let k=el('subset').value;let items=rows.filter(r=>k==='all'||r.split===k||r[k]===true);el('choice').replaceChildren();for(const r of items)el('choice').add(new Option(r.target+' · '+r.group,r.group));load();}function draw(){let c=el('view'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);if(!im.complete||!im.naturalWidth||!active)return;let s=el('step').selectedIndex;for(let j=0;j<2;j++)ctx.drawImage(im,s*256,Number(el(j?'second':'first').value)*128,256,128,0,j*256,512,256);}function load(){active=rows.find(r=>r.group===el('choice').value);if(!active){el('title').textContent='No eligible cases';el('body').replaceChildren();draw();return;}el('title').textContent=active.instruction+' · '+active.target;el('body').innerHTML=active.modes.map((m,i)=>'<tr><td>'+pretty[i]+'</td><td>'+yn(m.acquired)+'</td><td>'+yn(m.before)+'</td><td>'+yn(m.eligible)+'</td><td>'+yn(m.retained)+'</td><td>'+fixed(m.xy_acq)+' / '+fixed(m.xy_ret)+' mm</td><td>'+pc(m.acq_score)+' / '+pc(m.ret_score)+'</td></tr>').join('');im=new Image();im.onload=draw;im.src='frames/'+active.group+'.webp';}el('subset').onchange=filter;el('choice').onchange=load;for(const id of ['first','second','step'])el(id).onchange=draw;filter();</script></html>'''
    (dest/"index.html").write_text(template.replace("RECORDS",json.dumps(index,separators=(",",":")).replace("<","\\u003c")))
    assert len(index)==147

if __name__=="__main__":build()
