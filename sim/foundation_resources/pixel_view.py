"""A standalone, camera-synchronised viewer for all ten physically evaluated pixel tasks."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

NAMES={'geometry':'Trained visual encoder · geometry','direct':'Trained visual encoder · scalar',
       'frozen_geometry':'Frozen visual encoder · geometry','frozen_direct':'Frozen visual encoder · scalar',
       'fixed8':'Fixed eight controls'}


def frame_url(im):
    buf=BytesIO();Image.fromarray(im).save(buf,'WEBP',quality=60,method=2)
    return 'data:image/webp;base64,'+base64.b64encode(buf.getbuffer()).decode()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    args=p.parse_args();root=args.root
    result=json.loads((root/'outcomes.json').read_text())
    if result['n']!=10:raise ValueError('Viewer requires the complete registered cohort')
    episodes=[]
    for row in result['cases']:
        c=row['case'];key=f"t{c['task']:02d}_i{c['init']:02d}"
        arms={}
        for mode in NAMES:
            with np.load(root/'native'/(key+'_'+mode+'.npz')) as d:
                arms[mode]=dict(ticks=d['frame_times'].tolist(),cut=d['cuts'].tolist(),success=bool(d['success']),
                         front=[frame_url(im) for im in d['rgb']],wrist=[frame_url(im) for im in d['wrist']])
        by_tick=[set(r['cut']) for r in arms.values()];disagree=sorted(set.union(*by_tick)-set.intersection(*by_tick))
        episodes.append(dict(task=c['task'],init=c['init'],arms=arms,disagree=disagree))
    templ='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Learning a visual clock from the cost of actions</title><style>
:root{color-scheme:light}body{font:16px/1.5 system-ui,sans-serif;background:#f3f5f1;color:#13373a;margin:0 auto;padding:2rem 1rem;max-width:970px}
h1{font-size:clamp(2rem,4.2vw,3.6rem);line-height:1.03;letter-spacing:-.055em;max-width:15em;margin:.65rem 0}section{background:#fff;padding:1rem;margin:1rem 0;border-radius:.4rem}
p{max-width:78ch}select,button,input{font:inherit}button,select{padding:.3rem .7rem}label{display:inline-block;margin-right:.7rem}input[type=range]{width:min(39vw,400px);vertical-align:middle}
table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #d2ded9;padding:.27rem .4rem}td:not(:first-child),th:not(:first-child){text-align:right}
article{display:grid;grid-template-columns:minmax(12rem,1.1fr) repeat(2,minmax(5rem,.65fr)) minmax(11rem,1fr);gap:.8rem;align-items:center;border-top:1px solid #dde7e3;padding:.65rem 0}article img{display:block;width:100%;border-radius:.15rem}
small{display:block;color:#395958}canvas{width:100%;height:22px}summary{cursor:pointer}output{font-weight:700}
@media(max-width:650px){article{grid-template-columns:1fr 1fr}article b{grid-column:1/-1}article small{grid-column:1/-1}.scroll{overflow:auto}input[type=range]{width:55vw}}
</style><h1>Learning a visual clock from the cost of actions</h1>
<p>Each policy asks the same π0.5 motor to act twice in every 16 controls. Four models use a camera, task context, robot state and the previous action to choose the second query. The experiment crosses the choice of geometric turns or a scalar timing score with whether the action-cost gradient can train the image encoder.</p>
<section><h2>Ten native LIBERO-10 starts</h2><div class="scroll"><table><thead><tr><th>Controller</th><th>Goals reached</th><th>Motor calls</th><th>Applied controls</th></tr></thead><tbody id="summary"></tbody></table></div></section>
<section><h2>Compare the physical trajectories</h2><p>Each row shows the external and wrist views. The strips show when each controller requested a real motor plan. Camera views are sampled every 12 controls and held at the final frame after termination.</p>
<label>Native task <select id="case"></select></label><label>Control <input id="tick" type="range" min="0" value="0"> <output id="num"></output></label><button id="next">Next different query</button>
<div id="replays"></div></section><script>
const data=DATA, totals=TOTALS, names=NAMES;const sel=document.querySelector('#case'),tick=document.querySelector('#tick'),box=document.querySelector('#replays'),table=document.querySelector('#summary');
for(const [k,name] of Object.entries(names)){let r=table.insertRow(),x=totals[k];for(const v of [name,x.success+' / 10',x.calls,x.steps])r.insertCell().textContent=v}
data.forEach((x,i)=>sel.add(new Option('LIBERO-10 · task '+x.task+' · start '+x.init,i)));
function draw(){const e=data[+sel.value];tick.max=Math.max(...Object.values(e.arms).map(r=>r.ticks.at(-1)));let t=+tick.value;document.querySelector('#num').textContent=t;box.replaceChildren();
for(const [key,name] of Object.entries(names)){const r=e.arms[key],end=r.ticks.at(-1),el=document.createElement('article'),label=document.createElement('b');label.textContent=name;el.append(label);
let i=0;while(i+1<r.ticks.length&&r.ticks[i+1]<=t)i++;for(const [cam,alt] of [['front','External camera'],['wrist','Gripper camera']]){let im=document.createElement('img');im.src=r[cam][i];im.alt=alt+' at '+r.ticks[i];el.append(im)}
let text=document.createElement('small');text.textContent=(t>=end?(r.success?'Goal reached':'Horizon reached'):'Executing')+' · frame '+r.ticks[i]+' · '+r.cut.filter(c=>c<=t).length+' calls';
let canvas=document.createElement('canvas');canvas.width=360;canvas.height=22;let g=canvas.getContext('2d'),s=360/tick.max;g.fillStyle='#e1e8e5';g.fillRect(0,7,360,9);
r.cut.forEach((x,j)=>{let stop=r.cut[j+1]??end;g.fillStyle=j%2?'#68ab98':'#247c77';g.fillRect(x*s,5,Math.max(.6,(stop-x)*s-.6),13)});g.fillStyle='#a64921';g.fillRect(Math.min(t*s,358),0,2,22);text.append(canvas);el.append(text);box.append(el)}}
sel.onchange=()=>{tick.value=0;draw()};tick.oninput=draw;document.querySelector('#next').onclick=()=>{let e=data[+sel.value],next=e.disagree.find(x=>x>+tick.value);tick.value=next??0;draw()};draw();</script></html>'''
    html=templ.replace('DATA',json.dumps(episodes,separators=(',',':'))).replace('TOTALS',json.dumps(result['arms'])).replace('NAMES',json.dumps(NAMES))
    out=root/'viewer.html';tmp=out.with_suffix('.part');tmp.write_text(html);tmp.replace(out)


if __name__=='__main__':main()
