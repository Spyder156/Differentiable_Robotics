"""Render synchronized source visits, real native deployment footage and paired outcomes."""
from pathlib import Path
from io import BytesIO
import base64,html,json,sys
import numpy as np
from PIL import Image
from register import write

def coded(img):
    b=BytesIO();Image.fromarray(img).save(b,format='JPEG',quality=77);return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
def casekey(r):return f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}"
def cases(root,group,case):
    source=group!='test';k=casekey(case);ds={};pool=[];ix={}
    paths=[root/group/(k+'_'+a+'.npz')for a in ('expert','mixed')] if source else sorted((root/group).glob(k+'_*.npz'))
    for p in paths:
        with np.load(p)as d:
            name=p.stem[len(k)+1:];ims=d['rgb'];indices=[]
            for im in ims:
                uid=im.tobytes()
                if uid not in ix:ix[uid]=len(pool);pool.append(coded(im))
                indices.append(ix[uid])
            applied=d['applied'];ists=d['is_teacher'].astype(int).tolist() if source else None
            ds[name]=dict(ticks=d['rgb_tick'].tolist(),frames=indices,success=bool(d['success']),steps=len(applied),grip=applied[:,6].astype(int).tolist(),teacher=ists,calls=np.flatnonzero(d['teacher_call'] if source else d['cut']).tolist())
    target=root/'replay';target.mkdir(exist_ok=True);(target/(group+'_'+k+'.js')).write_text('window.record='+json.dumps(dict(arms=ds,images=pool),separators=(',',':'))+';')
def render(root):
    score=json.loads((root/'scores.json').read_text());design=json.loads((root/'protocol.json').read_text());roster={}
    for g in ('source','validation','test'):
        rows=design['test'] if g=='test' else [c for c in design['source']if c['split']==g]
        for c in rows:
            cases(root,g,c);k=casekey(c);roster[g+'_'+k]=g+' · '+k
    tb='<table><thead><tr><th>Training visits</th><th>Clock</th><th>Familiar, seed 11</th><th>Withheld, seed 11</th></tr></thead><tbody>'
    for arm in ['teacher','cold_fixed','expert_fixed','corrective_fixed','expert_direct','corrective_direct','expert_geometry','corrective_geometry']:
        c=[score['results'][g+'_11'][arm]for g in ('familiar','withheld')]
        labels={'teacher':('Validated ACT reference','Fixed 10'),'cold_fixed':('Original full coverage motor','Fixed 12')}
        fam,kind=labels[arm] if arm in labels else (('Teacher visits' if arm.startswith('expert')else 'Teacher and recovery visits'),arm.split('_')[-1])
        tb+='<tr><td>'+fam+'</td><td>'+kind+'</td>'+''.join(f"<td>{int(v['total'])} / {v['n']}</td>"for v in c)+'</tr>'
    opts=''.join(f'<option value="{k}">{html.escape(v)}</option>'for k,v in roster.items())
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Learning from the robot’s own deviations</title><style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;background:#f5f4ef;color:#152d31;margin:0}main{max-width:1050px;padding:38px 26px 55px;margin:auto}h1,h2{font-family:Georgia,serif;line-height:1.12;margin:0 0 14px}h1{font-size:clamp(35px,5vw,60px);max-width:820px}h2{font-size:28px;margin-top:37px}p{max-width:83ch}table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #bcc7c0;padding:7px}th{color:#345e58}.control{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}label{display:grid;gap:4px;font-size:.85rem}button,select{border:1px solid #9caea3;background:#fff;border-radius:4px;padding:7px;color:#18352a}#screen{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}figure{margin:0}img{display:block;width:100%;max-height:340px;object-fit:contain;background:#202c2a}figcaption{font-size:.9rem}input{width:100%}.note{color:#48625a;font-size:.92rem}a{color:#006553}</style><main><h1>Learning from the robot’s own deviations</h1><p>A source-trained action-sequence teacher demonstrates how to continue after the student has taken control. Two otherwise identical full-INERTIA students learn from equal numbers of ordered teacher actions. One sees nominal examples; the other also sees recovery.</p><figure><a href="native_recovery.pdf"><img src="native_recovery.png" alt="Actual exterior frames during matched source takeovers and held-out fixed-clock deployment" style="max-height:460px;background:white"></a><figcaption>First registered source and test states. Open the figure for its full-resolution PDF.</figcaption></figure><h2>Native task completion</h2>TABLE</table><p class="note">The familiar panel contains three tasks and the withheld panel contains two longer LIBERO-10 tasks. Each appears at two fresh starts for seed 11. Seeds 22 and 33 repeat one registered start per task. The complete paired numerical record includes all 140 evaluation trajectories.</p><h2>Inspect a physical start</h2><p>Choose a source record to see where the student moved and the teacher took control, or a test record to compare two deployed policies. The slider is indexed by executed action time. A completed episode holds its last photographed frame.</p><div class="control"><label>Physical start<select id="case">OPT</select></label><label>Left policy<select id="left"></select></label><label>Right policy<select id="right"></select></label><button id="play">Play</button></div><div id="screen"></div><label>Action time <input type="range" id="tick" min="0" step="1" value="0"></label><p id="status"></p><p class="note">The gripper label displays the actual simulator command. Open and close are native actions −1 and +1. The teacher chooses a complete proposal with twenty ordered actions and normally applies ten. A student issues two plans per complete 24 controls; a learned boundary can occur between controls 6 and 18. Exterior frames are archived every eight source ticks and ten deployment ticks.</p><p><a href="scores.json">Full scores</a> · <a href="protocol.json">Registered protocol</a> · <a href="sampling.json">Training window ledger</a></p></main><script>
const $=x=>document.getElementById(x);let D,timer,version=0;function load(){let n=++version,s=document.createElement('script');s.src='replay/'+$('case').value+'.js';s.onload=()=>{if(version===n){D=window.record;let names=Object.keys(D.arms);for(let b of ['left','right']){$(b).replaceChildren(...names.map(m=>new Option(m,m)))}$('left').value=names.includes('teacher')?'teacher':names[0];$('right').value=names.includes('corrective_geometry_11')?'corrective_geometry_11':names[names.length-1];$('tick').value=0;draw()}s.remove()};document.body.append(s)}function draw(){if(!D)return;let names=[$('left').value,$('right').value];$('tick').max=Math.max(...names.map(n=>D.arms[n].steps));let t=+$('tick').value;$('screen').replaceChildren();for(let name of names){let a=D.arms[name],i=a.ticks.findLastIndex(v=>v<=t),tt=Math.min(t,a.steps-1),f=document.createElement('figure'),im=document.createElement('img'),cap=document.createElement('figcaption');im.src=D.images[a.frames[i]];im.alt=name+' camera at action '+a.ticks[i];let stage=a.teacher?(a.teacher[tt]?'teacher controls':'cold student controls'):(a.calls.includes(tt)?'new plan':'current plan');cap.textContent=name+' · image at '+a.ticks[i]+' · '+stage+' · '+(a.grip[tt]>0?'close':'open')+' · '+(a.success?'task completed':'horizon reached')+' at '+a.steps;f.append(im,cap);$('screen').append(f)}$('status').textContent='Action '+t+' / '+$('tick').max}$('case').onchange=load;for(let c of ['left','right','tick'])$(c).oninput=draw;$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play'}else{timer=setInterval(()=>{$('tick').value=(+$('tick').value+3)%(+$('tick').max+1);draw()},90);$('play').textContent='Pause'}};load()</script></html>'''
    (root/'index.html').write_text(page.replace('TABLE',tb).replace('OPT',opts))
if __name__=='__main__':render(Path(sys.argv[1]))
