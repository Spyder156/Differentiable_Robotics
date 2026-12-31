"""Write the source-audited pass comparison and a real paired camera/action example."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from attention_motor import Refiner
from attention_motor_diagram import diagram


def embed(rgb):
    buffer=io.BytesIO();Image.fromarray(rgb).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('windows',type=Path)
    args=p.parse_args();r=args.root;fit=r/'goal_fit';report=json.loads((fit/'verified_cuda.json').read_text())
    train=json.loads((fit/'source.json').read_text());method=Refiner.load(fit/'two_11.pt')
    torch.set_num_threads(1)
    held=sorted(p for p in args.windows.glob('*.npz') if int(p.stem.split('_')[1]) not in train['train_tasks'])
    example=held[0];tid=int(example.stem.split('_')[1]);method.set_goal_text(method.sentences[tid])
    with np.load(example) as arr:
        rgb,q,plan,target,tick=[arr[k][0] for k in ('rgb','robot','plan','actions','ticks')]
    one,cache=method.begin(rgb,q,plan);two=method.finish(cache)
    curves=np.stack([plan,one,two,target]).tolist()
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Revising the ordered robot plan</title><style>
:root{font:17px/1.45 system-ui;color:#152d31;background:#faf9f5}body{max-width:940px;margin:36px auto;padding:0 20px 52px}h1{font-family:Georgia,serif;font-size:clamp(32px,5vw,58px);line-height:1.02;max-width:760px}h2{font:600 28px Georgia,serif;margin-top:34px}table{border-collapse:collapse;width:100%}td,th{padding:7px 8px;text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}.camera{display:grid;grid-template-columns:100px repeat(3,1fr);align-items:center;gap:6px;text-align:center}.camera img{width:100%;image-rendering:pixelated}.muted,figcaption{color:#4b6264;font-size:15px}svg{max-width:100%;height:auto}select{padding:5px}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}.stat{padding:14px 18px;border-left:4px solid #227c78;background:#eaf2ed}a{color:#145b69}code{overflow-wrap:anywhere}</style>
<h1>Can a second look improve an ordered robot plan?</h1>
<p>The released π0.5 policy proposes ten arm and gripper commands. A small network reads exterior and wrist images at three observed times, the instruction, the measured robot state and the proposal. Cross-attention updates each command. The same network can revise those ten commands a second time using the cached first pass.</p>'''
    html+=diagram(False)
    src=report['source'];h=report['held'];html+=f"<p class='stat'><b>{src['train']} training windows</b> · {src['train_episodes']} demonstrations · 18 instructions. Strength calibration used {src['validation']} windows. Independent imitation scoring used {h['windows']} windows from {h['episodes']} demonstrations and {h['tasks']} other instructions.</p>"
    html+="<h2>What changed on the unseen instructions?</h2><p>Arm-command error is the mean absolute error across six coordinates. Every instruction has equal weight. Intervals resample the 12 instruction identities and average the three paired training seeds. Negative changes favor the refiner. Actual task success is evaluated separately in LIBERO.</p><table><tr><th>Model and executed passes</th><th>Arm error</th><th>Change vs stock [95% interval]</th></tr>"
    table=report['held_instruction_balanced']['source_alpha']
    names={'stock':'Released motor','one_pass1':'One-pass training · one pass','two_pass1':'Two-pass training · first pass','two_pass2':'Two-pass training · both passes','shared_pass1':'Joint training · first pass','shared_pass2':'Joint training · both passes'}
    for key,label in names.items():
        value=table[key];d=value['delta_stock']
        html+=f"<tr><td>{label}</td><td>{value['mean_mae']:.4f}</td><td>{d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]</td></tr>"
    html+='</table><p class="muted">Each readout uses a residual strength selected on source validation only. <a href="goal_fit/verified_cuda.json">Same-strength and unscaled comparisons</a></p>'
    html+=f"<h2>One held-out decision</h2><p><b>{method.sentences[tid].capitalize()}.</b> The first available held-out archive window was selected by filename, before examining its output. Recorded control {int(tick)}.</p><div class='camera'><div></div><b>−4 ticks</b><b>−2 ticks</b><b>Current</b>"
    for vi,label in enumerate(('Exterior','Wrist')):
        html+='<b>'+label+'</b>'+''.join(f'<img alt="{label} camera at relative tick {offset}" src="{embed(rgb[t,vi])}">' for t,offset in enumerate((-4,-2,0)))
    html+="</div><p>Compare all ten proposed controls with the demonstration. The two-pass-trained network supplies both learned curves on exactly the same input. In seed 11, both passes use strength 0.25.</p><label>Native action coordinate <select id='axis'></select></label><div id='plot'></div>"
    colors=['#304656','#df8c1a','#a73869','#177e70'];labels=['π0.5 stock','After one pass','After two passes','Demonstrated action']
    html+='<div class="legend">'+''.join(f'<b style="color:{c}">{l}</b>' for c,l in zip(colors,labels))+'</div>'
    html+='<script>const curves='+json.dumps(curves)+', colors='+json.dumps(colors)+''';
const axes=['X translation','Y translation','Z translation','X rotation','Y rotation','Z rotation','Gripper'];
const axis=document.getElementById('axis');axes.forEach((a,i)=>axis.add(new Option(a,i)));
function draw(){const k=+axis.value,ys=curves.flatMap(a=>a.map(q=>q[k]));let lo=Math.min(...ys),hi=Math.max(...ys);const pad=Math.max(.06,(hi-lo)*.12);lo-=pad;hi+=pad;
const xx=i=>49+73*i, yy=v=>170-140*(v-lo)/(hi-lo); let parts=['<svg viewBox="0 0 740 205" role="img" aria-label="Ten ordered commands for selected action coordinate">'];
for(let j=0;j<=3;j++){const v=lo+j*(hi-lo)/3,y=yy(v);parts.push('<path stroke="#d8deda" d="M48 '+y+'h659"/><text x="42" y="'+(y+4)+'" text-anchor="end" font-size="11">'+v.toFixed(2)+'</text>')}
curves.forEach((a,i)=>parts.push('<polyline fill="none" stroke="'+colors[i]+'" stroke-width="'+(i==3?3:2)+'" points="'+a.map((q,t)=>xx(t)+','+yy(q[k])).join(' ')+'"/>'));
for(let j=0;j<10;j++)parts.push('<text font-size="12" x="'+xx(j)+'" y="194" text-anchor="middle">'+(j+1)+'</text>');parts.push('</svg>');document.getElementById('plot').innerHTML=parts.join('');}axis.onchange=draw;draw();</script>'''
    if (fit/'jaw_reachability.json').exists():
        jaw=json.loads((fit/'jaw_reachability.json').read_text())['rows']['two_11/pass2']
        html+=f"<h2>Which jaw errors could the model correct?</h2><p>The released motor disagreed with the demonstration on {jaw['stock_missed']} of {jaw['controls']:,} held open/close commands. The two-pass residual could move the continuous jaw command by at most {jaw['max_abs_write']:.2f}. Of those {jaw['stock_missed']} errors, <b>{jaw['potential_corrections']} fell within reach of the decision threshold.</b> The physical arm trajectory can still change the next observation and therefore a later motor query. <a href='goal_fit/jaw_reachability.json'>All calibrated seeds and passes</a></p>"
    rt=report['runtime'];html+=f"<h2>Deployment check</h2><p>Median single-window model time on {rt['hardware']} was {rt['ms']['begin']:.2f} ms for the first pass and {rt['ms']['finish_increment']:.2f} ms for the additional cached pass. These times exclude the base π0.5 inference and simulator. Cached and separate forward calls agreed to {max(rt['parity'].values()):.2g} maximum absolute error on a real source-validation window.</p>"
    html+='<p>Attention ranges over three past/current observations. At each of the ten action slots, the causal action mixer can use the current and earlier proposed commands. The learned image encoder is a small CNN trained on source demonstrations. The historical training exposure of the released π0.5 motor is separate from the refiner split.</p><p><a href="goal_fit/source.json">Source file receipt</a> · <a href="goal_fit/weights_lock.json">Frozen weights</a> · <a href="goal_fit/held.json">Independent demonstration measurements</a></p>'
    (r/'index.html').write_text(html)


if __name__=='__main__':main()
