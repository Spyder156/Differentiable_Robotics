"""Build a portable dual-camera comparison with physical labels and an optional trained-reader overlay."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

EVENTS = ("preclose", "close", "grasp", "grasp4", "lift", "decision", "later")
MODES = ("prefix_all", "causal_all", "prefix_vision", "prefix_state", "last_all")
INDEX = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>When did the robot know it had the object?</title><style>
*{box-sizing:border-box}body{margin:0;background:#f9f8f4;color:#17282b;font:16px/1.45 system-ui}main{max-width:1160px;margin:0 auto;padding:32px 22px}h1{font-size:clamp(32px,5vw,50px);font-weight:640;letter-spacing:-.05em;line-height:1.06;max-width:820px;margin:.2em 0}h2{font-size:22px;margin:24px 0 8px}h3{font-size:17px;margin:12px 0 5px}p{max-width:82ch}header{border-bottom:1px solid #bac6c2;padding-bottom:16px}select,button{background:white;border:1px solid #899b96;border-radius:4px;padding:7px 10px;font:inherit}label{display:inline-flex;align-items:center;gap:8px}#scene{max-width:100%}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:12px 0}.compare{display:grid;grid-template-columns:1fr 1fr;gap:14px}.arm{min-width:0}.views{display:grid;grid-template-columns:1fr 1fr;gap:3px}figure{margin:0}canvas.camera{display:block;width:100%;height:auto;background:#e1e6de;image-rendering:auto}figcaption,small,.meta{font-size:13px;color:#455751}.truth{font-variant-numeric:tabular-nums;min-height:2.8em;padding:.4em 0}.score{color:#0a5649}#slider{flex:1;min-width:135px;accent-color:#0b7862}#graph,#projection{width:100%;height:auto;background:white;border:1px solid #ccd5d0;display:block}#graph{max-height:230px}#projection{max-width:680px}.orange{color:#a34917}.green{color:#007756}a{color:#00596c}a:focus-visible,button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #17559f}details{padding:8px 0}table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;padding:7px;border-bottom:1px solid #cdd6d2}.sections{margin:16px 0 24px}@media(max-width:640px){main{padding:19px 11px}.compare{gap:6px}.views{grid-template-columns:1fr}h3{font-size:14px}.truth{font-size:13px}}
</style><main><header><h1>When did the robot know it had the object?</h1><p>Two executions receive the same arm and gripper commands. A small change in object position or contact can leave one grasp empty. Inspect both camera streams and the simulator’s named-object measurements at the same control tick.</p></header>
<div class="controls"><label>Execution pair <select id="scene"></select></label></div><div id="spec"></div><div class="compare" id="arms"></div>
<div class="controls"><button id="play">Play</button><input id="slider" aria-label="Current control tick" type="range" min="0" value="0"><b id="time"></b></div><div class="controls" id="marks"></div>
<div id="learned" hidden><h2>Estimated probability of stable acquisition</h2><div class="controls"><label>Observer <select id="observer"></select></label><label>Readout <select id="component"><option value="latest">latest observed token</option><option value="earlier">same closure token, re-read later</option></select></label></div><canvas id="graph" width="940" height="185"></canvas><p class="meta">Points use only frames available by that landmark. Segments join measured readouts. A closure-token readout can change as newly observed frames enter the prefix mixer.</p>
<div id="projbox" hidden><h3>Trajectory of the enriched token</h3><canvas id="projection" width="640" height="215"></canvas><div class="meta" id="projtext"></div></div></div>
<h2>How the pair was chosen</h2><p id="select_note"></p><p>The contact and object-height measurements below the cameras are private simulator labels used for evaluation. The observer receives the registered cameras, measured robot state, applied commands and task query. The movement tape supplies the alignment landmarks. One control tick is 50 ms.</p><div class="sections" id="links"></div></main>
<script src="evidence_data.js"></script><script>
const E=window.EVIDENCE,$=id=>document.getElementById(id),sel=$('scene'),plot=$('graph'),c=plot.getContext('2d');let cur,images=[],timer=0,t=0,ready=false;
const colors=['#007756','#af521a'],args=[['rgb','Exterior'],['wrist','Wrist']];E.cases.forEach((s,j)=>sel.add(new Option(s.title,j)));for(const k of E.observers)$('observer').add(new Option(k,k));$('select_note').textContent=E.selection;
function reset(){clearInterval(timer);timer=0;$('play').textContent='Play';cur=E.cases[+sel.value];$('spec').textContent=cur.instruction+' · '+cur.target.replaceAll('_',' ')+' · '+cur.split+' · native init '+cur.init;$('arms').innerHTML='';images=[];cur.arms.forEach((a,i)=>{let h=document.createElement('section');h.className='arm';h.innerHTML='<h3 class="'+(i?'orange':'green')+'">'+a.title+'</h3><div class="views"></div><div class="truth" id="truth'+i+'"></div>';for(const [v,cap] of args){let f=document.createElement('figure');f.innerHTML='<canvas class="camera" width="128" height="128" id="cam'+i+v+'"></canvas><figcaption>'+cap+'</figcaption>';h.querySelector('.views').appendChild(f);let im=new Image();im.onload=draw;im.src=a[v];images[i+v]=im} $('arms').appendChild(h)});$('slider').max=cur.ticks.length-1;t=Math.max(0,cur.ticks.findIndex(v=>v>=cur.landmarks.close));$('slider').value=t;
$('marks').innerHTML='';for(const key of ['close','grasp','lift','decision']){let b=document.createElement('button');b.textContent=key+' '+cur.landmarks[key];b.onclick=()=>{let j=cur.ticks.findIndex(v=>v>=cur.landmarks[key]);t=j<0?cur.ticks.length-1:j;$('slider').value=t;draw()};$('marks').appendChild(b)}$('learned').hidden=!cur.arms[0].scores;draw()}
function draw(){if(!cur)return;const tick=cur.ticks[t];$('time').textContent='Tick '+tick;cur.arms.forEach((a,i)=>{for(const [v] of args){let im=images[i+v],el=$('cam'+i+v);if(el&&im&&im.complete&&im.naturalWidth){el.getContext('2d').drawImage(im,(t%12)*128,Math.floor(t/12)*128,128,128,0,0,128,128)}}let e=$('truth'+i);if(e)e.textContent=(a.grasp[t]?'Bilateral grasp':(a.touch[t]?'Single-sided contact':'No finger contact'))+' · object rise '+a.mm[t].toFixed(1)+' mm · applied grip '+(a.gripper[t]>0?'close':'open')});if(!cur.arms[0].scores)return;
const obs=$('observer').value,k=$('component').value,m=cur.steps;const dx=x=>44+(x-cur.ticks[0])/(cur.ticks.at(-1)-cur.ticks[0])*870,dy=y=>151-123*y;c.clearRect(0,0,940,185);c.font='13px system-ui';for(const n of [0,.5,1]){c.fillStyle='#50615b';c.fillText(n.toFixed(1),10,dy(n)+4);c.strokeStyle='#e1e6e1';c.beginPath();c.moveTo(42,dy(n));c.lineTo(920,dy(n));c.stroke()}c.strokeStyle='#7d8982';c.beginPath();c.moveTo(dx(tick),14);c.lineTo(dx(tick),155);c.stroke();cur.arms.forEach((a,i)=>{const vs=a.scores[obs]?.[k];if(!vs)return;c.strokeStyle=colors[i];c.fillStyle=colors[i];c.lineWidth=2.5;c.beginPath();m.forEach((p,j)=>{let x=dx(p),y=dy(vs[j]);if(j)c.lineTo(x,y);else c.moveTo(x,y)});c.stroke();m.forEach((p,j)=>{c.beginPath();c.arc(dx(p),dy(vs[j]),3.5,0,7);c.fill()})});c.fillStyle='#455751';c.fillText('Source control tick',760,178);
const pg=$('projection'),pc=pg.getContext('2d'),has=!!cur.arms[0].scores[obs]?.['pc_'+k];$('projbox').hidden=!has;if(!has)return;const lines=cur.arms.map(a=>a.scores[obs]['pc_'+k]);let xy=lines.flat(),bounds=[0,1].map(d=>[Math.min(...xy.map(p=>p[d])),Math.max(...xy.map(p=>p[d]))]);function trans(p,d){let [l,h]=bounds[d];return (d===0?35:190)+(d===0?570:-155)*(p[d]-l)/Math.max(.01,h-l)}pc.clearRect(0,0,640,215);lines.forEach((ln,i)=>{pc.strokeStyle=colors[i];pc.fillStyle=colors[i];pc.lineWidth=2.2;pc.beginPath();ln.forEach((p,j)=>j?pc.lineTo(trans(p,0),trans(p,1)):pc.moveTo(trans(p,0),trans(p,1)));pc.stroke();ln.forEach((p,j)=>{pc.beginPath();pc.arc(trans(p,0),trans(p,1),j===Math.max(0,m.filter(x=>x<=tick).length-1)?6:3,0,7);pc.fill()})});$('projtext').textContent='PC1 and PC2 of the full 128D state. Basis fitted on source-validation states only. These two axes explain '+Math.round(100*E.explained[obs])+'% of validation variance. Tangent retrieval uses every coordinate.'}
$('slider').oninput=()=>{t=+$('slider').value;draw()};sel.onchange=reset;$('observer').onchange=draw;$('component').onchange=draw;$('play').onclick=()=>{if(timer){clearInterval(timer);timer=0;$('play').textContent='Play'}else{timer=setInterval(()=>{t=(t+1)%cur.ticks.length;$('slider').value=t;draw()},85);$('play').textContent='Pause'}};if(E.links)$('links').innerHTML=E.links;reset();
</script></html>"""


def write_tiles(frames, dest):
    out = Image.new("RGB", (12*128, ((len(frames)+11)//12)*128))
    for j, im in enumerate(frames):
        out.paste(Image.fromarray(im), (j%12*128, j//12*128))
    out.save(dest, format="WEBP",lossless=True,method=2)


def projections(root):
    bases = {}
    for m in MODES:
        f = root/"scores/validation"/(m+"_s11")/"states.npz"
        if not f.exists():
            continue
        with np.load(f) as x:
            a = np.concatenate([x[k].astype(np.float32) for k in x.files])
        center = a.mean(0)
        d = a-center
        eigen, vectors = np.linalg.eigh(d.T@d)
        bases[m] = center, vectors[:, -2:][:, ::-1], float(eigen[-2:].sum()/eigen.sum())
    return bases


def example_scores(root, split, uid, basis):
    res = {}
    for mode in MODES:
        folder = root/"scores"/split/(mode+"_s11")
        if not (folder/"scores.npz").exists():
            continue
        with np.load(folder/"scores.npz") as f:
            i = f["ids"].tolist().index(uid)
            res[mode] = dict(latest=[float(f[k][i]) for k in EVENTS],
                             earlier=[float(f[k+"_past"][i]) for k in EVENTS])
        if mode in basis and (folder/"states.npz").exists():
            ctr, v, _ = basis[mode]
            with np.load(folder/"states.npz") as f:
                for name, suffix in (("latest", "_last"), ("earlier", "_past")):
                    y = np.stack([f[k+suffix][i] for k in EVENTS]).astype(float)
                    res[mode]["pc_"+name] = ((y-ctr)@v).round(5).tolist()
    return res


def main(root, preview=False):
    folder = root/("preview" if preview else "reader")
    folder.mkdir(exist_ok=True)
    img = folder/"images"
    img.mkdir(exist_ok=True)
    cases = []
    basis = {} if preview else projections(root)
    candidates = collections.defaultdict(list)
    for line in (root/"manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        candidates[r["group"]].append(r)
    task_used = set()
    nulls = 0
    for group, rows in sorted(candidates.items(),key=lambda x:(x[1][0]["split"],x[0])):
        row = rows[0]
        split = row["split"]
        if preview and split!="train" or not preview and split not in ("newtask", "newlayout"):
            continue
        ref = next(x for x in rows if x["mode"]=="nominal")
        for mode in ("slick","slip","offset_far","offset_near"):
            variant = next(x for x in rows if x["mode"]==mode)
            paths = [root/"data"/split/(x["id"]+".npz") for x in [ref,variant]]
            if not all(p.exists() for p in paths):
                continue
            labels = []
            for p in paths:
                with np.load(p) as f:
                    idx=int(f["truth_target"])
                    h=(f["truth_positions"][:,idx,2]-f["truth_z0"][idx]>=.025)&f["truth_grasp"][:,idx]
                    stable=np.zeros_like(h)
                    stable[2:]=h[:-2]&h[1:-1]&h[2:]
                    ticks=f["ticks"]
                    good=(ticks>=int(f["ref_grasp"])-20)&(ticks<=int(f["decision"]))
                    labels.append(bool(stable[good].any()))
            eq = labels[0]==labels[1]
            bucket = (row["task_name"],mode,eq)
            if bucket in task_used or eq and (preview or nulls>=3) or not eq and sum(k[0]==row["task_name"] and not k[2] for k in task_used)>=2:
                continue
            task_used.add(bucket)
            nulls += int(eq)
            with np.load(paths[0]) as a,np.load(paths[1]) as b:
                ticks,ia,ib=np.intersect1d(a["ticks"],b["ticks"],return_indices=True)
                marks=dict(close=int(a["ref_close"]),grasp=int(a["ref_grasp"]),lift=int(a["ref_lift"]),decision=int(a["decision"]))
                marks.update(preclose=marks["close"]-4, grasp4=marks["grasp"]+4,later=marks["decision"]+12)
                obj=str(a["truth_objects"][int(a["truth_target"])])
                doc=dict(split=split,target=obj,instruction=str(a["language"]),init=int(row["init"]),group=group,
                         title=row["task_name"]+" · "+obj.replace("_"," ")+" · "+mode+(" · same outcome" if eq else ""),
                         landmarks=marks,steps=[marks[k] for k in EVENTS],ticks=ticks.tolist(),arms=[])
                for d,ii,rr,y in ((a,ia,ref,labels[0]),(b,ib,variant,labels[1])):
                    ix=int(d["truth_target"])
                    branch=dict(title=rr["mode"].replace("_"," ")+" · "+("stable acquisition" if y else "acquisition failed"),
                       grasp=d["truth_grasp"][ii,ix].astype(int).tolist(),mm=((d["truth_positions"][ii,ix,2]-d["truth_z0"][ix])*1000).round(2).tolist(),
                       touch=d["truth_touch"][ii,ix].any(1).astype(int).tolist(),gripper=np.r_[d["previous"][6],d["actions"][:,6]][ii].tolist())
                    for v in ("rgb","wrist"):
                        fp=img/(rr["id"]+"_"+v+".webp")
                        if not fp.exists():write_tiles(d[v][ii],fp)
                        branch[v]="images/"+fp.name
                    sc={} if preview else example_scores(root,split,rr["id"],basis)
                    if sc:branch["scores"]=sc
                    doc["arms"].append(branch)
                cases.append(doc)
            if preview and len(cases)>=4:break
        if preview and len(cases)>=4:break
    assert cases
    out=dict(cases=cases,observers=list(MODES),explained={k:v[2] for k,v in basis.items()},selection=(
        "Source-only preview. These are the first four available pairs in deterministic task and tape order with different sustained acquisition outcomes." if preview else
        "Examples use the first informative matched trials for each represented task, up to two intervention types per task, plus up to three same-outcome controls. Selection uses native labels and excludes observer scores. Aggregate results include every registered trial."),
        links="" if preview else '<a href="../control_reader/index.html">Actual recovery rollouts</a> · <a href="../atlas/index.html">Interactive cross-object turn atlas</a> · <a href="../index.html">Full measured results</a> · <a href="../protocol.json">Acquisition protocol</a> · <a href="../recovery/outcomes.json">Native recovery returns</a> · <a href="../tangent_protocol.json">Tangent retrieval protocol</a>')
    (folder/"evidence_data.js").write_text("window.EVIDENCE="+json.dumps(out,separators=(",",":"))+";")
    (folder/"index.html").write_text(INDEX)
    print(folder, len(cases))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--preview",action="store_true")
    a=p.parse_args();main(a.root,a.preview)
