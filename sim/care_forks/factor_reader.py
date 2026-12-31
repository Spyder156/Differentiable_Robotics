"""Show component experiments and distinguish nominal from actually altered commands."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from enrich import OUT,ARMS,digest,record
from study import ROOT

def build():
    summary=OUT/'summary.json' if (OUT/'summary.json').is_file()else OUT/'progress.json';result=json.loads(summary.read_text());rows=json.loads((OUT/'verified_cases.json').read_text());out=ROOT/'reader/jaw-factorial';out.mkdir(parents=True,exist_ok=True);images=out/'frames';images.mkdir(exist_ok=True);cases=[]
    for c in rows:
        items=[];f=c['event']
        for key in ARMS:
            with np.load(OUT/'branches'/(c['id']+'_'+key+'.npz'))as z:
                frames=z['frames'];ext=z['front_film'];wr=z['wrist_film'];size=ext.shape[1];atlas=np.vstack([np.concatenate(ext,axis=1),np.concatenate(wr,axis=1)])
                file=images/(c['id']+'_'+key+'.webp')
                if not file.exists():Image.fromarray(atlas).save(file,'WEBP',lossless=True,method=1)
                a=z['a'];lo=max(0,f-8);hi=min(len(a),f+20);lag=np.arange(lo,hi)-f
                items.append(dict(key=key,path=str(file.relative_to(out)),size=size,frames=frames.tolist(),goals=int(z['goal']),steps=len(a),calls=len(z['launch']),
                    native_jaw=a[lo:hi,6].tolist(),xyz_cmd=np.linalg.norm(a[lo:hi,:3],axis=1).tolist(),lag=lag.tolist()))
        cases.append(dict(id=c['id'],event=f,tag=c['tag'],strict=c['strict'],next_jaw=c['next_jaw'],offset=c['offset'],arms=items))
    (out/'data.js').write_text('const cases='+json.dumps(cases,separators=(',',':'))+';')
    (out/'summary.json').write_text(summary.read_text())
    m=result['all'];ft=result.get('heldout_flip',{});numbers=', '.join(str(m['controls'][k]['goals'])for k in ARMS)
    intro=f"{m['n']} exact paired forks from {result['unique_starts']} native resets. Goals in the five displayed policies were {numbers}, respectively. Among held-out reversals, {ft.get('n',0)} matched events qualified. Every branch used a fresh ACT query every ten native controls."
    (out/'index.html').write_text(DOC.replace('__INTRO__',intro))
    record(out/'verified.json',dict(cases=len(cases),films=len(cases)*len(ARMS),data=digest(out/'data.js'),native=digest(summary)))

DOC='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Arm and jaw timing</title><style>body{max-width:1140px;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#233730}h1,h2{font-family:Georgia,serif;line-height:1.1}h1{font-size:2.6rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}.grid article{border:1px solid #acbbb0;padding:.65rem}.photos{display:flex}.photos canvas{width:50%;image-rendering:pixelated}.trace{width:100%;height:auto}select,button,input{font:inherit;max-width:95%}span{color:#5c6e66}.controls{display:flex;gap:1rem;flex-wrap:wrap;align-items:center}</style><a href="../results.html">Main matched-fork study</a><h1>Was it the arm, or the gripper?</h1><p>At the first impending change in the issued jaw command, slow the arm and jaw together or separately for four controls. A nearby steady-jaw window from the same reset has the same plan age. Five independent simulator futures expose whether the robot actually delayed a gripper command and whether that changed the task.</p><p>__INTRO__</p><p>All eligible and unsupported physical starts are counted in <a href="summary.json">the native summary</a>. Selecting the stable comparison uses the original recorded plan history; it describes a diagnostic comparison.</p><div class="controls"><label>Case <select id="id"></select></label><button id="fj">Fork</button><label>Control <input id="time" type="range" min="0"></label><span id="cur"></span></div><h2 id="why"></h2><div class="grid" id="grid"></div><p>Each card shows the real exterior and wrist frames. Beneath the image, the green line shows applied jaw sign; purple shows the magnitude of the applied translation command. A vertical rule marks the physical fork.</p><script src="data.js"></script><script>
const full=['Normal','Slow arm + jaw','Slow arm only','Slow jaw only','Hold both'];const E=x=>document.getElementById(x);let active,imgs,token=0;cases.forEach((c,i)=>E('id').add(new Option(c.id,i)));
function select(){const seq=++token;active=cases[E('id').selectedIndex];E('fj').onclick=()=>{E('time').value=active.event;draw()};E('why').textContent=active.tag==='flip'?'ACT predicted a jaw change '+active.offset+' controls ahead.':'Stable jaw, time-matched comparison.';E('time').max=Math.max(...active.arms.map(x=>x.steps));E('time').value=active.event;E('grid').replaceChildren();imgs=[];
active.arms.forEach((a,i)=>{let el=document.createElement('article');el.innerHTML='<strong>'+full[i]+'</strong><p>'+(a.goals?'Goal reached':'Goal missed')+' · '+a.calls+' queries</p><div class="photos"><canvas width="'+a.size+'" height="'+a.size+'"></canvas><canvas width="'+a.size+'" height="'+a.size+'"></canvas></div><canvas class="trace" width="220" height="72"></canvas>';E('grid').append(el);let img=new Image();imgs.push(img);img.onload=()=>seq===token&&draw();img.src=a.path});draw()}
function draw(){let t=+E('time').value;E('cur').textContent=t+' / '+E('time').max;active.arms.forEach((a,i)=>{let el=E('grid').children[i];if(!el)return;let j=a.frames.findLastIndex(f=>f<=t);if(imgs[i]?.naturalWidth)el.querySelectorAll('.photos canvas').forEach((cn,v)=>cn.getContext('2d').drawImage(imgs[i],j*a.size,v*a.size,a.size,a.size,0,0,a.size,a.size));
let c=el.querySelector('.trace').getContext('2d');c.fillStyle='#f1f5f0';c.fillRect(0,0,220,72);let x=k=>6+(k+8)*7.6;c.strokeStyle='#838e84';c.beginPath();c.moveTo(x(0),0);c.lineTo(x(0),72);c.stroke();for(let [values,color,fy]of [[a.native_jaw,'#267556',v=>28-13*v],[a.xyz_cmd,'#8960a0',v=>66-16*v]]){c.strokeStyle=color;c.lineWidth=1.8;c.beginPath();values.forEach((v,z)=>z?c.lineTo(x(a.lag[z]),fy(v)):c.moveTo(x(a.lag[z]),fy(v)));c.stroke()}})}
E('time').oninput=draw;E('id').onchange=select;select()</script></html>'''
if __name__=='__main__':build()
