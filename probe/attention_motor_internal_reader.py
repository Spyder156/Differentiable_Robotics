"""Illustrate actual common-start native behavior of the four action experts."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from attention_motor_diagram import diagram


def contact_sheet(frames):
    length=len(frames);width=frames.shape[1];cols=8
    sheet=Image.new('RGB',(cols*width,((length+cols-1)//cols)*width))
    for j,v in enumerate(frames):sheet.paste(Image.fromarray(v),((j%cols)*width,(j//cols)*width))
    io_buffer=io.BytesIO();sheet.save(io_buffer,format='JPEG',quality=82)
    return 'data:image/jpeg;base64,'+base64.b64encode(io_buffer.getvalue()).decode()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    score=json.loads((root/'native_scores.json').read_text())
    inp=json.loads((root/'input_receipt.json').read_text())
    scopes={'adaptation_source':'Source instruction','adaptation_excluded':'Excluded from adaptation','long_motor_excluded':'Excluded from both miniature training stages','all':'All'}
    group=score['task_strata']
    labels={'parent':'Warm parent','continue':'Current-state control','one':'Motion · one pass','two':'Motion · two passes'}
    s='''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Learning inside the action expert</title><style>
body{max-width:1050px;margin:40px auto;padding:0 22px 40px;background:#fbfaf6;color:#163136;font:16px/1.48 system-ui}h1,h2{font-family:Georgia,serif;line-height:1.12}h1{font-size:clamp(34px,5.5vw,60px)}h2{margin-top:35px}td,th{padding:8px;border-bottom:1px solid #c4cfcc;text-align:right}td:first-child,th:first-child{text-align:left}table{border-collapse:collapse;width:100%}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.grid canvas{width:100%;image-rendering:pixelated}.grid b{display:block}.small{color:#4d6364;font-size:14px}input{width:80%}a{color:#006968}.callout{padding:14px 18px;background:#eaf2ed;border-left:4px solid #34786a}@media(max-width:630px){.grid{grid-template-columns:repeat(2,1fr)}td,th{padding:4px;font-size:13px}}</style>
<h1>Learning inside the action expert</h1><p>The miniature OpenPI policy generates ten ordered controls by solving a flow over four velocity evaluations. At each evaluation, the proposed action tokens attend to two cameras, the language instruction, the robot state and the commands already executed. The correction enters before the two original action-expert transformer blocks, so each correction can change the remaining flow trajectory.</p>
<p class=callout>The parent, current-state continuation, and one- and two-pass motion continuations share the motor checkpoint, four flow steps, eight-control execution interval, simulator reset, and diffusion noise on matching calls. Motion uses five observed states and the full signed change of direction. The current-state control repeats its latest observation and sets the signed change to zero.</p>'''
    s+=diagram(True)
    s+=f"<h2>Whole-task goals</h2><p>These are new closed-loop LIBERO rollouts. Each arm ran 3 training seeds on the same 32 instruction/layout combinations. The robot input includes measured finger positions and the previously applied gripper command.</p><table><tr><th>Instruction group</th>"+''.join(f'<th>{l}</th>' for l in labels.values())+"</tr>"
    for k,label in scopes.items():
        g=group[k];n=g['continue_vs_parent']['n']
        scores=[g['continue_vs_parent']['goals'][1],g['continue_vs_parent']['goals'][0],g['one_vs_continue']['goals'][0],g['two_vs_continue']['goals'][0]]
        s+=f"<tr><td>{label}</td>"+''.join(f'<td>{v}/{n}</td>' for v in scores)+'</tr>'
    s+='</table><p class=small>All short instructions were present in the warm motor’s original training. Six short test instructions were excluded from the new adapter training. Four long instructions were excluded from both training stages. Seeds share physical task starts; task-clustered comparisons retain that pairing.</p>'
    ag=group['all'];s+='<table><tr><th>Paired comparison</th><th>New successes</th><th>Lost successes</th><th>Task-mean difference [95% interval]</th></tr>'
    for key,desc in [('continue_vs_parent','Current-state continuation vs warm'),('one_vs_continue','One-pass motion vs current state'),('two_vs_continue','Two-pass motion vs current state'),('two_vs_one','Two vs one motion pass'),('two1_vs_two','First pass of two-trained vs both'),('twoerase_vs_two','Erase signed change, same weights')]:
        c=ag[key];lo,hi=c['interval'];s+=f"<tr><td>{desc} ({c['n']} pairs)</td><td>{c['gain']}</td><td>{c['loss']}</td><td>{100*c['difference']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] pp</td></tr>"
    s+='</table><h2>Replay the realized arms</h2><p>Choose a case and scrub through native control ticks. Each panel uses its own observed exterior and wrist camera frames. A finished episode holds its final image. Examples are the first alphabetical two-pass gain and loss against current-state continuation, when present, plus the first registered example.</p>'
    paths=sorted((root/'native').glob('*/*_continue_at8.npz'))
    choices={};payload=[]
    for p in paths:
        paths_by={arm:Path(str(p).replace('_continue_at8.npz',f'_{arm}_at8.npz')) for arm in labels}
        with np.load(p) as c,np.load(paths_by['two']) as t:a,b=bool(t['success']),bool(c['success'])
        choices.setdefault('First registered',paths_by)
        if a!=b:choices.setdefault('First two-pass gain' if a else 'First two-pass loss',paths_by)
    for name,files in choices.items():
        d={}
        for arm,path in files.items():
            with np.load(path,allow_pickle=False) as z:
                d[arm]=dict(ticks=z['frames'].tolist(),end=int(z['steps']),success=bool(z['success']),
                         exterior=contact_sheet(z['front']),wrist=contact_sheet(z['wrist']),width=int(z['front'].shape[1]),instruction=str(z['instruction'].item()))
        payload.append(dict(label=name+' · '+files['parent'].stem.replace('_parent_at8','')+' · seed '+files['parent'].parent.name,methods=d))
    s+='<select id="casepick"></select><p id=instruction></p><div class=grid>'+''.join(f'<div><b>{label}</b><canvas width=128 height=64 id="{k}"></canvas><small id="{k}mark"></small></div>' for k,label in labels.items())+'</div><p><input type=range id=tick value=0 min=0><output id=when></output></p>'
    s+='<script>const data='+json.dumps(payload)+''';const cache=new Map;
function frames(uri){if(!cache.has(uri)){const im=new Image;cache.set(uri,im);im.onload=draw;im.src=uri}return cache.get(uri)}
data.forEach((v,i)=>casepick.add(new Option(v.label,i)));function draw(){const d=data[+casepick.value].methods;tick.max=Math.max(...Object.values(d).map(v=>v.end));const t=+tick.value;instruction.textContent=d.parent.instruction;when.textContent='Tick '+t;
Object.entries(d).forEach(([k,r])=>{const c=document.getElementById(k),cx=c.getContext('2d');let i=0;while(i+1<r.ticks.length&&r.ticks[i+1]<=t)i++;
const w=r.width;for(const [j,u] of [r.exterior,r.wrist].entries()){const im=frames(u);if(im.complete&&im.naturalWidth)cx.drawImage(im,(i%8)*w,Math.floor(i/8)*w,w,w,j*64,0,64,64)}
document.getElementById(k+'mark').textContent=(r.success?'Goal achieved':'Goal missed')+' · '+r.end+' controls';})}casepick.onchange=()=>{tick.value=0;draw()};tick.oninput=draw;draw();</script>'''
    s+=f"<h2>Source and checks</h2><p>Adapter training used {inp['frames']['train']:,} recorded frames in {inp['episodes']['train']} demonstrations. The three motor seeds each started from 38,400 previously completed updates. Every adapter received 2,400 identical source minibatches at each seed. All nine initial velocity and physical 10×7 action comparisons had exactly zero maximum difference on a real measured history.</p><p><a href='protocol.json'>Registered protocol</a> · <a href='input_receipt.json'>Public demonstration hashes</a> · <a href='measured_parity.json'>Warm-start checks</a> · <a href='native_scores.json'>Raw episode checksums and paired outcomes</a></p>"
    (root/'index.html').write_text(s)
if __name__=='__main__':main()
