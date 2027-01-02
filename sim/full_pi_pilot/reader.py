"""Create a local, offline stereo replay of every independently verified native cohort."""
import html
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from score import NATIVE,main as score
from timing import main as timing

OUT=NATIVE/'reader'


def make():
    score();timing()
    d=json.loads((NATIVE/'scores.json').read_text())
    if not d['trajectories']:return
    latency=json.loads((NATIVE/'latency.json').read_text())['arms']
    OUT.mkdir(exist_ok=True)
    table=[];clips={}
    for step,arms in sorted(d['cases'].items()):
        for arm,case_rows in sorted(arms.items()):
            lat=latency[arm+'/'+step]
            summary=d['summary'][step][arm]
            whole=summary['all'];short=summary['source_instructions'];long=summary['held_instructions']
            row=[str(int(step.removeprefix('step'))),arm,f"{whole['goals']}/{whole['cases']}",f"{short['goals']}/{short['cases']}",f"{long['goals']}/{long['cases']}",f"{whole['queries']:,}",f"{whole['controls']:,}",f"{lat['warm']['all']['mean_ms']:.2f}"]
            table.append('<tr>'+''.join('<td>'+html.escape(s)+'</td>' for s in row)+'</tr>')
            for cid,item in case_rows.items():
                f=NATIVE/'trials'/arm/step/(cid+'.npz')
                target=OUT/'frames'/arm/step/(cid+'.webp');target.parent.mkdir(parents=True,exist_ok=True)
                with np.load(f,allow_pickle=False) as raw:
                    if not target.exists():
                        shots=raw['photos'];n,_,h,w,_=shots.shape
                        sprite=Image.new('RGB',(8*2*w,((n+7)//8)*h))
                        for j,photo in enumerate(shots):
                            sprite.paste(Image.fromarray(np.concatenate(photo,axis=1)),((j%8)*w*2,(j//8)*h))
                        sprite.save(target,format='WEBP',quality=79,method=2)
                    clips.setdefault(step,{}).setdefault(arm,{})[cid]=dict(image=str(target.relative_to(OUT)),frames=raw['frame_ticks'].tolist(),open=raw['open'].tolist(),end=item['steps'],goal=item['goal'],text=str(raw['instruction']))

    code="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Full-size π0.5 from random initialization</title><style>body{max-width:1050px;margin:2em auto;padding:0 1em;font:16px/1.55 system-ui;color:#193328;background:#fafbf7}h1,h2{line-height:1.14}p{max-width:84ch}table{border-collapse:collapse;width:100%;font-size:.92em}th,td{padding:.35em;border-bottom:1px solid #bdc8c0;text-align:right}th:first-child,td:first-child{text-align:left}.controls{display:flex;flex-wrap:wrap;gap:.85em}label{display:grid;font-weight:600}select,button,input{font:inherit}canvas{width:min(100%,420px);display:block;image-rendering:pixelated}#side{display:flex;gap:1em;flex-wrap:wrap}figure{margin:.6em 0;flex:1;min-width:260px}a{color:#25724a}.scroll{overflow-x:auto}</style><h1>Full-size π0.5 from random initialization</h1><p>Each closed-loop rollout starts from one of 16 registered LIBERO states. The stock clock commits five actions at a time. The adaptive clock chooses the second plan within each ten-control block. Both issue two real plans per completed block. The fixed-clock transfer applies that same cadence to the trained motion checkpoint.</p><div class="scroll"><table><tr><th>Updates</th><th>Policy</th><th>Goals</th><th>Short</th><th>Held long</th><th>Queries</th><th>Controls</th><th>Warm ms/control</th></tr>__TABLE__</table></div><p>The 12 short starts use instructions represented in the demonstration roster. Four starts use previously excluded long instructions. Warm latency averages wall time to materialize the next action on the A100, excluding the first episode of each checkpoint, simulator stepping and restoration.</p><h2>Inspect a matched start</h2><div class="controls"><label>Training updates<select id="step"></select></label><label>Start<select id="case"></select></label><label>Left policy<select id="left"></select></label><label>Right policy<select id="right"></select></label></div><h3 id="title"></h3><div id="side"><figure><canvas id="l" width="192" height="96"></canvas><figcaption id="ld"></figcaption></figure><figure><canvas id="r" width="192" height="96"></canvas><figcaption id="rd"></figcaption></figure></div><label>Physical control <input id="tick" type="range" value="0" min="0"></label><button id="play">Play</button><p>Each pair of panels shows the exterior camera on the left and the wrist camera on the right. Each view displays the latest saved frame at or before the chosen control. The final predicate is the conjunction of the official task goals.</p><p><a href="../scores.json">Per-start native results</a> · <a href="../latency.json">First-use and warm timings</a> · <a href="../registration.json">Original roster</a></p><script>const D=__DATA__,E=x=>document.getElementById(x),add=(e,a)=>{e.innerHTML='';for(let v of a)e.add(new Option(v,v))};let active={},imgs={},timer=null;add(E('step'),Object.keys(D).sort());E('step').selectedIndex=E('step').length-1;function arms(){let g=D[E('step').value],keys=Object.keys(g).sort();add(E('left'),keys);add(E('right'),keys);E('right').value=keys.includes('turn')?'turn':keys[keys.length-1];add(E('case'),Object.keys(g[keys[0]]).sort());change()}function change(){clearInterval(timer);timer=null;E('play').textContent='Play';let g=D[E('step').value],cid=E('case').value;active={l:g[E('left').value][cid],r:g[E('right').value][cid]};imgs={};for(let k of ['l','r']){let im=new Image();im.onload=draw;im.src=active[k].image;imgs[k]=im}E('title').textContent=active.l.text;E('tick').max=Math.max(active.l.end,active.r.end);E('tick').value=0;draw()}function draw(){let t=+E('tick').value;for(let k of ['l','r']){let x=active[k],im=imgs[k];if(!im||!im.naturalWidth)continue;let a=Math.min(t,x.end),i=x.frames.findLastIndex(n=>n<=a);E(k).getContext('2d').drawImage(im,(i%8)*192,Math.floor(i/8)*96,192,96,0,0,192,96);let last=x.open.filter(n=>n<=a).at(-1);E(k+'d').textContent='Control '+a+' · recorded frame '+x.frames[i]+' · last query '+last+' · '+x.open.length+' total queries · '+(x.goal?'goal reached':'goal missed')}}E('step').onchange=arms;for(let x of ['case','left','right'])E(x).onchange=change;E('tick').oninput=draw;E('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;E('play').textContent='Play';return}E('play').textContent='Pause';timer=setInterval(()=>{if(+E('tick').value>=+E('tick').max){E('play').click();return}E('tick').value=+E('tick').value+2;draw()},100)};arms()</script></html>"""
    page=code.replace('__TABLE__',''.join(table)).replace('__DATA__',json.dumps(clips,separators=(',',':')).replace('</','<\\/'))
    dst=OUT/'index.html';tmp=dst.with_suffix('.tmp');tmp.write_text(page);tmp.replace(dst)


if __name__=='__main__':make()
