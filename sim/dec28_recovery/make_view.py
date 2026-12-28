"""Embed a native camera and feedback trace for all prespecified mechanism contrasts."""
from pathlib import Path
import sys,base64,json
from io import BytesIO
import numpy as np
from PIL import Image
def photo(a):
    b=BytesIO();Image.fromarray(a).save(b,format='WEBP',quality=69);return 'data:image/webp;base64,'+base64.b64encode(b.getvalue()).decode()
def main(root,version='v1'):
    lock=json.loads((root/('actor_v2.json' if version=='v2' else 'actor_lock.json')).read_text());methods=list(lock['results']);validation=root/lock.get('validation_folder','validation')
    if version=='v2':
        from validate import stats
        lock['results']['relative_stale']=stats(validation/'relative_stale');methods=list(lock['results'])
    selected=lock['chosen'];stale='relative_stale' if version=='v2' and selected=='relative' else 'stale';items=[]
    for case in ['nominal_none','empty_none','nominal_approached_mug_shift','empty_plate_shift']:
        files=sorted((validation/selected).glob('g*_'+case+'.json'))
        # Show one successful and one failed or discordant example where available; never infer frequency from these frames.
        avail=[]
        for f in files:
            records={m:json.loads((validation/m/f.name).read_text())for m in methods}
            for g in [0,1]:
                ok=[next(v['success'][g]for v in records[m]['branches'] if v['chosen']==g)for m in [selected,stale]]
                avail.append((ok,f,g,records))
        keys={};used=set()
        for k,match in [('first physical example',lambda v:True),('first selected/stale disagreement',lambda v:v[0]!=v[1]),('first failed recovery',lambda v:not v[0])]:
            a=next((r for r in avail if match(r[0])),None)
            if a is None:continue
            _,f,g,recs=a
            if (f,g) in used:continue
            used.add((f,g));arms={}
            for m in methods:
                rec=next(v for v in recs[m]['branches'] if v['chosen']==g)
                with np.load(validation/m/(f.stem+f'_b{g+1}.npz'))as d:
                    arms[m]=dict(images=[photo(im)for im in d['rgb']],times=d['ticks'].tolist(),success=bool(rec['success'][g]),events=rec['events'],
                        estimated=np.round(d['observations'],4).tolist(),actual=np.round(d['diagnostic_xyz'][:,[g,2],:2],4).tolist() if 'diagnostic_xyz' in d else [],
                        actual_t=d['diagnostic_ticks'].tolist() if 'diagnostic_ticks' in d else [],q=np.round(d['q'][:,:3],4).tolist(),grip=np.round(d['action'][:,-1],3).tolist())
            items.append(dict(id=f.stem,goal=['white','red'][g],why=k,arms=arms))
    rows=''.join(f'<tr><td>{m}</td><td>{v["success"]}/{v["n"]}</td>'+''.join('<td>'+str(v['conditions'][c][0])+'/'+str(v['conditions'][c][1])+'</td>'for c in ['nominal_none','empty_none','nominal_approached_mug_shift','empty_plate_shift'])+'</tr>'for m,v in lock['results'].items())
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can a learned actor recover a mug from pixels?</title><style>body{font:16px/1.5 system-ui;color:#18382e;background:#fafaf5;margin:2em auto;padding:0 1.5em;max-width:1040px}h1{font-size:clamp(2.5em,5vw,4.2em);line-height:1.05;max-width:15em}p{max-width:78ch}table{border-collapse:collapse}td,th{border-bottom:1px solid #c8d6d0;text-align:left;padding:.55em}select,button,input{font:inherit}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.7em}article{background:#fff;border:1px solid #cedbd2;padding:.6em}img{width:100%}small{display:block}.scroll{overflow-x:auto}</style><h1>Can a learned actor recover a mug from pixels?</h1><p>The robot receives an external camera frame, its measured state, its last command and a color instruction. A learned visual reader estimates the instructed mug and the plate. The learned motor controls all seven arm and gripper commands. The initial approach is scripted. No simulator object coordinates reach the actor.</p><h2>Forced recovery on validation</h2><p>Every controller executed both forced retries from each of the same 32 physical histories. The learned switched feedback actor and its neural residual were fitted from earlier action demonstrations. The direct neural motor uses a time embedding, robot state and image-predicted coordinates. The stale actor keeps its initial visual estimate through execution.</p><div class="scroll"><table><tr><th>Actor</th><th>All</th><th>Nominal</th><th>Empty</th><th>Mug moved after release</th><th>Plate moved after lift</th></tr>ROWS</table></div><h2>Real camera rollouts</h2><label>Trial <select id="trial"></select></label> <label>Control <input id="tick" type="range" min="0" max="230" value="0"></label> <span id="count"></span><div id="cards"></div><p id="why"></p><script>const data=DATA;const select=document.querySelector('#trial'),tick=document.querySelector('#tick');data.forEach((r,i)=>select.add(new Option(r.id+' · '+r.goal,i)));function el(t,x){const v=document.createElement(t);v.textContent=x;return v}function draw(){let r=data[+select.value],t=+tick.value;document.querySelector('#count').textContent=t;const cards=document.querySelector('#cards');cards.replaceChildren();for(const [m,a]of Object.entries(r.arms)){let j=0;while(j+1<a.times.length&&a.times[j+1]<=t)j++;const v=el('article','');v.append(el('b',m));let im=new Image();im.src=a.images[j];im.alt='Native camera at control '+a.times[j];v.append(im,el('small','Camera control '+a.times[j]+' · endpoint '+(a.success?'success':'miss')));const e=a.estimated.filter(x=>x[0]<=t).at(-1);if(e)v.append(el('small','Estimated mug XY '+e.slice(1,3).map(x=>x.toFixed(3)).join(', ')+' m'),el('small','Estimated plate XY '+e.slice(3,5).map(x=>x.toFixed(3)).join(', ')+' m'));if(a.actual_t.length){let k=0;while(k+1<a.actual_t.length&&a.actual_t[k+1]<=t)k++;let obs=a.actual[k];v.append(el('small','Evaluator-only mug XY '+obs[0].map(x=>x.toFixed(3)).join(', ')),el('small','Evaluator-only plate XY '+obs[1].map(x=>x.toFixed(3)).join(', ')))}cards.append(v)}document.querySelector('#why').textContent='Displayed as the '+r.why+'. The full table includes all recorded successes and failures.'}select.onchange=tick.oninput=draw;draw()</script>'''
    (root/('actor_viewer_'+version+'.html')).write_text(html.replace('ROWS',rows).replace('DATA',json.dumps(items,separators=(',',':'))))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'v1')
