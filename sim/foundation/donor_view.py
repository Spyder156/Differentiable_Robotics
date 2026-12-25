"""Build a portable camera replay for paired online, donated and fixed-eight clocks."""
import argparse
import base64
from collections import defaultdict
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

LABELS={'geometry':'Online geometry','donor':'Other-start rhythm','fixed8':'Fixed eight'}


def frame_url(image):
    buf=BytesIO();Image.fromarray(image).save(buf,'WEBP',quality=68,method=2)
    return 'data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    out=a.root/'donor_clock';metrics=json.loads((out/'metrics.json').read_text())
    if int(metrics['n'])!=32:raise ValueError('The physical donor panel is incomplete')
    specs={tuple(x['spec']):x for x in json.loads((out/'schedules.json').read_text())}
    cases=sorted(metrics['cases'],key=lambda r:(r['suite'],r['task'],r['init']))
    picked={}
    for sign,label in [(1,'online succeeds'),(-1,'donated succeeds'),(0,'same outcome')]:
        subset=[r for r in cases if int(r['outcomes']['geometry'])-int(r['outcomes']['donor'])==sign]
        if subset:
            r=subset[0];picked[r['suite'],r['task'],r['init']]=label
    examples=[];table=[]
    for r in cases:
        key=r['suite'],r['task'],r['init'];s=specs[key];wave=f"wave{s['wave']}";name=f'{key[0]}_t{key[1]:02}_i{key[2]:02}'
        paths={arm:a.root/'native'/wave/arm for arm in ['geometry','fixed8']}
        paths['donor']=out/'native'/wave/'donor_geometry'
        records={arm:json.loads((folder/(name+'.json')).read_text()) for arm,folder in paths.items()}
        title=records['geometry']['instruction'];status={arm:('goal' if row['success'] else 'timeout') for arm,row in records.items()}
        table.append('<tr><th>'+escape(title)+'</th><td>'+str(key[2])+'</td>'+''.join(
            f'<td>{status[arm]} · {row["steps"]}</td>' for arm,row in [(arm,records[arm]) for arm in LABELS])+'</tr>')
        if key not in picked:continue
        traces={}
        for arm,row in records.items():
            with np.load(paths[arm]/row['trace']) as d:
                traces[arm]=dict(calls=row['cut_steps'],end=row['steps'],goal=row['success'],ticks=d['frame_steps'].tolist(),
                    external=[frame_url(im) for im in d['rgb']],wrist=[frame_url(im) for im in d['wrist']])
        examples.append(dict(title=f'{title} · start {key[2]} · {picked[key]}',donor=s['donor'][2],
                             patterns=s['complete_blocks'],traces=traces))
    totals=''.join('<tr><th>'+name+'</th>'+''.join('<td>'+str(metrics['totals'][arm][k])+'</td>' for k in ['success','calls','steps'])+'</tr>' for arm,name in LABELS.items())
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene-responsive timing versus a same-task rhythm</title><style>
    body{background:#f6f7f4;color:#133236;font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem}h1{line-height:1.14}h2{font-size:1.2rem}table{width:100%;border-collapse:collapse;background:white;margin:.7rem 0;font-size:.85rem}th,td{padding:.4em;text-align:left;border-bottom:1px solid #d5dddd}.scroll{overflow:auto}label{display:block;margin:.7em 0}input{width:min(65%,520px)}select{font:inherit;max-width:100%}article{background:white;margin:.4rem 0;padding:.6rem;display:grid;grid-template-columns:9rem repeat(2,minmax(80px,150px)) 1fr;gap:.8rem;align-items:center}article img{width:100%}small{display:block}canvas{width:100%;height:20px}@media(max-width:620px){article{grid-template-columns:6rem 1fr 1fr}article small{grid-column:1/-1}}
    </style><h1>Scene-responsive timing versus a same-task rhythm</h1><p>The geometric controller decides when to query π0.5 from the current camera and robot history. The donated control follows the ordered, complete 32-step timing patterns from the other initial state of the same task. It repeats those blocks when necessary. Both motors see the current robot and cameras whenever they query.</p><h2>Paired native starts · COUNT</h2><table><thead><tr><th>Clock</th><th>Goals reached</th><th>Planner calls</th><th>Controls</th></tr></thead><tbody>TOTALS</tbody></table><details><summary>Every scored instruction and start</summary><div class="scroll"><table><thead><tr><th>Instruction</th><th>Start</th><th>Online geometry</th><th>Other-start rhythm</th><th>Fixed eight</th></tr></thead><tbody>CASES</tbody></table></div></details>
    <h2>Matched physical trajectories</h2><label>Episode <select id="case"></select></label><label>Native step <input id="step" type="range" min="0" step="1" value="0"> <b id="now"></b></label><p id="donor"></p><main id="rows"></main><p><small>Each strip marks genuine plan launches. The external and wrist cameras are sampled every eight controls and at the terminal state. The display holds the last frame after termination. Examples select the first sorted online win, donated win and tie available.</small></p><script>
    const episodes=REPLAYS,names={geometry:'Online geometry',donor:'Other-start rhythm',fixed8:'Fixed eight'};
    const choose=document.querySelector('#case'),step=document.querySelector('#step'),rows=document.querySelector('#rows');
    episodes.forEach((e,i)=>choose.add(new Option(e.title,i)));
    function render(){rows.replaceChildren();let e=episodes[+choose.value];step.max=Math.max(...Object.values(e.traces).map(r=>r.end));let t=+step.value;document.querySelector('#now').textContent=t;
    let block=Math.floor(t/32)%e.patterns.length;document.querySelector('#donor').textContent='Donor start '+e.donor+' · Block '+(block+1)+' of '+e.patterns.length+' · Registered launch offsets '+e.patterns[block].join(', ');
    for(const arm of Object.keys(names)){let r=e.traces[arm],index=0;while(index+1<r.ticks.length&&r.ticks[index+1]<=t)index++;let card=document.createElement('article'),title=document.createElement('b');title.textContent=names[arm];card.append(title);
    for(const cam of ['external','wrist']){let img=document.createElement('img');img.src=r[cam][index];img.alt=cam+' camera at '+r.ticks[index];card.append(img)}let details=document.createElement('small');details.textContent=(t>=r.end?(r.goal?'Goal reached':'Horizon reached'):'Executing')+' · Frame '+r.ticks[index]+' · '+r.calls.filter(x=>x<=t).length+' plans';
    let bar=document.createElement('canvas');bar.width=400;bar.height=20;let cx=bar.getContext('2d'),s=400/step.max;cx.fillStyle='#d0dcdc';cx.fillRect(0,6,400,8);r.calls.forEach((x,i)=>{let end=r.calls[i+1]??r.end;cx.fillStyle=i%2?'#22726d':'#72b8a7';cx.fillRect(x*s,5,Math.max(1,(end-x)*s-1),10)});cx.fillStyle='#172f32';cx.fillRect(Math.min(398,t*s),0,2,20);details.append(bar);card.append(details);rows.append(card)}}
    choose.onchange=()=>{step.value=0;render()};step.oninput=render;if(episodes.length)render();</script></html>"""
    result=html.replace('COUNT',str(metrics['n'])).replace('TOTALS',totals).replace('CASES',''.join(table)).replace(
        'const episodes=REPLAYS','const episodes='+json.dumps(examples).replace('</','<\\/'))
    tmp=out/'viewer.part';tmp.write_text(result);tmp.replace(out/'viewer.html')


if __name__=='__main__':main()
