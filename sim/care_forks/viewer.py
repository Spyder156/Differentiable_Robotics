"""Render the paired native camera recordings with a shared real control clock."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from study import ROOT,ARMS,record,digest

def make(split,partial=False):
    from figure import build
    build(split,partial)
    out=ROOT/'reader';out.mkdir(exist_ok=True)
    name_key=split+'-preview' if partial else split
    bundle=out/name_key;bundle.mkdir(exist_ok=True)
    rows=json.loads((ROOT/split/'release/cases.json').read_text());gallery=[]
    for c in rows:
        arms=[]
        for arm in ARMS:
            path=ROOT/split/'branches'/(c['id']+'_'+arm+'.npz')
            with np.load(path) as src:
                steps=src['frames'];front=src['front_film'];wrist=src['wrist_film'];n=len(steps);w=front.shape[2];h=front.shape[1]
                pic=bundle/(c['id']+'_'+arm+'.webp')
                if not pic.exists():
                    # Two rows store synchronous views at each timestamp; lossless pixels correspond to actual acquired native recordings.
                    atlas=np.zeros((2*h,w*n,3),np.uint8)
                    for i,(a,b)in enumerate(zip(front,wrist)):
                        atlas[:h,i*w:(i+1)*w]=a;atlas[h:,i*w:(i+1)*w]=b
                    Image.fromarray(atlas).save(pic,'WEBP',lossless=True,method=1)
                title=str(src['task_name'])
                targets=src['targets'];grasp=src['grasp'];rise=src['rise'];clauses=src['clauses']
                lift=(grasp[:,targets]&(rise[:,targets]>=.025)).any(1) if len(targets)else np.zeros(len(grasp),bool)
                arms.append(dict(image=str(pic.relative_to(out)),frames=steps.tolist(),size=[w,h],goal=int(src['goal']),calls=int(len(src['launch'])),
                    steps=int(src['steps']),first_held_lift=int(np.argmax(lift))if np.any(lift)else None,final_predicates=clauses[-1].astype(int).tolist()))
        gallery.append(dict(id=c['id'],instruction=title,fork=c['fork'],stratum=c['stratum'],exposure=c['exposure'],strict=c['strict'],arms=arms))
    (out/(name_key+'.js')).write_text('const cases='+json.dumps(gallery,separators=(',',':'))+';')
    name={'fit':'source','validation':'source validation','test':'held-out'}[split]
    (out/(name_key+'.html')).write_text(PAGE.replace('__SPLIT__',name_key).replace('__NAME__',name).replace('__PIPELINE__','fork-design-preview' if partial else 'fork-design'))
    if split=='test' and not partial:
        (out/'index.html').write_text((out/'test.html').read_text())
    record(bundle/'verified.json',dict(cases=len(rows),films=len(rows)*len(ARMS),source=split,metadata=digest(out/(name_key+'.js')),native=digest(ROOT/split/('release/progress.json' if partial else 'release/verified.json'))))

PAGE='''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Matched care interventions — __NAME__</title><style>
*{box-sizing:border-box}body{font:16px/1.45 system-ui,sans-serif;color:#1f3030;background:#f4f5f1;margin:0}header,main{max-width:1200px;margin:auto;padding:1.25rem}header{padding-top:2.5rem}h1{font:clamp(2rem,5vw,3.4rem)/1.05 Georgia,serif;margin:0 0 .8rem}h2{font:1.6rem Georgia,serif;margin:.65rem 0}p{max-width:80ch}.controls{display:flex;flex-wrap:wrap;gap:1rem;align-items:end}label{display:grid;gap:.2rem}select,button,input{font:inherit;max-width:100%}button,select{background:white;border:1px solid #83908b;padding:.35rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:.9rem}article{background:#fff;border:1px solid #c6cfca;padding:.65rem}h3{margin:0}.views{display:flex;gap:4px}.views div{width:50%;font-size:.8rem}canvas{width:100%;height:auto;display:block;image-rendering:pixelated;background:#ddd}input[type=range]{width:min(50vw,600px)}.yes{color:#126041}.no{color:#99412e}nav a{margin-right:1rem}</style>
<header><nav><a href="results.html">Findings and budgets</a><a href="test.html">Held-out starts</a><a href="fit.html">Source</a><a href="validation.html">Source validation</a></nav><h1>When does changing the plan help?</h1><p>Each case runs six futures from the same robot history. Compare the issued motor commands with a four-control slowdown, a brief hold, and an extra camera-based plan query. Each pair of images shows the external and wrist camera at a common simulator time.</p></header><main>
<div class="controls"><label>Outcome filter<select id="filter"><option value="all">All registered cases</option><option value="changed">Any terminal goal changed</option><option value="slow">Slowing rescued a failed attempt</option><option value="harms">Slowing spoiled a successful attempt</option><option value="refresh">Holding then refreshing rescued a failed attempt</option></select></label><label>Select __NAME__ case<select id="case"></select></label></div>
<h2 id="title"></h2><p id="desc"></p>
<details><summary>View the measured embedding turn and experiment design</summary><div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap"><canvas id="turnPC" width="230" height="140" style="width:230px;height:140px;image-rendering:auto"></canvas><p id="turnText" style="max-width:55ch"></p></div><a href="__PIPELINE__.pdf"><img src="__PIPELINE__.png" style="max-width:100%" alt="Measured cameras, action queue, geometric observer and six simulated interventions"></a></details><div class="controls"><button id="play">Play</button><button id="jump">Jump to fork</button><label>Shared control tick <input type="range" id="time" min="0"></label><output id="timeLabel"></output></div><div class="grid" id="grid"></div><p>Frames are recorded every 12 native controls and at the terminal state. The displayed frame is the latest stored one by the selected time. After termination, that branch keeps its last frame. A held lift requires measured grasp on a task-referenced object and ≥25 mm rise. Complete predicates define task success.</p>
<script src="__SPLIT__.js"></script><script src="__SPLIT__-geometry.js"></script><script>
const names=['Normal','Half speed','Hold then refresh','Hold only','Normal then refresh','Refresh immediately']; const el=id=>document.getElementById(id);let active=null,imgs=[],timer=null,epoch=0;
function reload(){const t=el('filter').value;let valid=cases.filter(c=>{let g=c.arms.map(a=>a.goal);return t==='all'||(c.strict&&(t==='changed'?Math.min(...g)!==Math.max(...g):t==='slow'?g[1]>g[0]:t==='harms'?g[1]<g[0]:g[2]>g[0]))});el('case').replaceChildren(...valid.map(c=>new Option(c.id,c.id)));choose()}
function showTurn(){let ctx=el('turnPC').getContext('2d');ctx.fillStyle='#f5f7f1';ctx.fillRect(0,0,230,140);let g=geometryData.surfaces[active.id];if(!g){el('turnText').textContent='The strict event did not qualify for a shared geometric measurement.';return}
let pts=g.p.map(p=>[p[0]-g.p[1][0],p[1]-g.p[1][1]]),zoom=48/Math.max(.00001,...pts.flatMap(p=>p.map(Math.abs)));pts=pts.map(p=>[115+p[0]*zoom,70-p[1]*zoom]);ctx.strokeStyle='#28644f';ctx.lineWidth=3;ctx.beginPath();pts.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();pts.forEach(([x,y],j)=>{ctx.beginPath();ctx.fillStyle=['#879b8e','#44866a','#da764b'][j];ctx.arc(x,y,5,0,7);ctx.fill()});el('turnText').textContent='Bend in all 96 dimensions: '+g.bend.toFixed(2)+'; signed component: '+g.signed.toFixed(2)+'; causal rank among earlier eligible bends: '+Math.round(100*g.rank)+'%. Three points use common training PCA axes and a per-event zoom; the orange point is current. Both axes together explain '+Math.round(100*(geometryData.variance[0]+geometryData.variance[1]))+'% of source state variance.'}
function choose(){const i=++epoch;active=cases.find(c=>c.id===el('case').value);if(!active){el('title').textContent='No matching cases';el('grid').replaceChildren();return}el('title').textContent=active.instruction;showTurn();el('desc').textContent='Fork '+active.fork+' · '+active.stratum+' selection · '+active.exposure.replaceAll('_',' ')+' · '+(active.strict?'all six pre-fork histories verified':'see audit for unreached or mismatched prefix');el('time').max=Math.max(...active.arms.map(a=>a.steps));el('time').value=Math.max(0,active.fork);el('grid').replaceChildren();imgs=[];
active.arms.forEach((a,k)=>{let box=document.createElement('article');let v=document.createElement('div');v.className='views';box.innerHTML='<h3>'+names[k]+'</h3><span class="'+(a.goal?'yes':'no')+'">'+(a.goal?'Goal reached':'Goal missed')+'</span> · '+a.calls+' queries · '+a.steps+' controls';for(const view of ['External','Wrist']){let part=document.createElement('div');let cn=document.createElement('canvas');cn.width=a.size[0];cn.height=a.size[1];cn.id='v'+k+view;part.append(cn,view);v.append(part)}box.append(v);let s=document.createElement('small');s.textContent='First held lift '+(a.first_held_lift??'none')+' · final predicates '+a.final_predicates.join(' ');box.append(s);el('grid').append(box);let im=new Image();imgs.push(im);im.onload=()=>{if(i===epoch)draw()};im.src=a.image});draw()}
function draw(){if(!active)return;let t=Number(el('time').value);el('timeLabel').textContent=t+' / '+el('time').max;active.arms.forEach((a,k)=>{let img=imgs[k];if(!img||!img.naturalWidth)return;let i=a.frames.findLastIndex(s=>s<=t);let [w,h]=a.size;['External','Wrist'].forEach((name,r)=>el('v'+k+name).getContext('2d').drawImage(img,i*w,r*h,w,h,0,0,w,h))})}
el('filter').onchange=reload;el('case').onchange=choose;el('time').oninput=draw;el('jump').onclick=()=>{el('time').value=Math.max(0,active?.fork||0);draw()};el('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;el('play').textContent='Play'}else{el('play').textContent='Pause';timer=setInterval(()=>{el('time').value=(Number(el('time').value)+2)%(Number(el('time').max)+1);draw()},110)}};reload();const wanted=new URLSearchParams(location.search).get('case');if(wanted&&cases.some(c=>c.id===wanted)){el('case').value=wanted;choose()}</script></main></html>'''

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['fit','validation','test']);p.add_argument('--partial',action='store_true');a=p.parse_args();make(a.split,a.partial)
