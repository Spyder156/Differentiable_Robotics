"""Open actual trajectories, task results and the chart of the same camera frames."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from score import read


def encode(frame):
    f=io.BytesIO();Image.fromarray(frame).save(f,'WEBP',quality=78)
    return 'data:image/webp;base64,'+base64.b64encode(f.getvalue()).decode()


def display_coords(z,ck):
    x=(z.astype('f')-ck['vm'].numpy())/ck['vs'].numpy()
    y,w=np.split(x.reshape(-1,18,128),2,axis=-1)
    def bounded(key):
        v=ck['chart.'+key].numpy()
        return .75*v/np.sqrt(1+(v*v).sum())
    a,b=bounded('left'),bounded('right');s=np.exp(.3*np.tanh(ck['chart.gain'].numpy()))
    u=w+np.tanh(y@a.T);v=y+np.tanh(u@b.T)
    changed=(np.concatenate((v,u),axis=-1)*s).reshape(x.shape)
    both=np.concatenate((x,changed));both-=both.mean(0);g=both@both.T
    val,vec=np.linalg.eigh(g);pc=(vec[:,-2:]*np.sqrt(val[-2:])).astype(float)
    return dict(raw=pc[:len(x)].tolist(),chart=pc[len(x):].tolist(),
                variance=float(val[-2:].sum()/max(val.sum(),1e-9)))


def render(root):
    summary=read(root/'summary.json');audit=read(root/'chart_audit.json');source=read(root/'transfer_results.json')
    examples=[];ck=torch.load(root/'strong_models/turn_11.pt',weights_only=True,map_location='cpu')['state']
    for suite in ('object','10'):
        clips={};coords=None;name=''
        for label,directory,tag in [('Original geometry',root.parent,'turn_11_turn'),('Charted geometry',root,'turn_11_turn'),
                                    ('Same charted motor, source durations',root,'turn_11_duration_draw'),('Charted direct gate',root,'direct_11_direct')]:
            with np.load(directory/'strong_native'/tag/f'{suite}_t00_i09.npz') as z:
                clips[label]=dict(ticks=z['frames'].tolist(),frames=[encode(im) for im in z['rgb']],cuts=z['launch'].tolist(),success=bool(z['success']))
                if label=='Charted geometry':
                    coords=display_coords(z['z'],ck);name=str(z['task_name']).replace('_',' ')
        examples.append(dict(suite=suite,name=name,clips=clips,coords=coords))
    q=summary['paired']['charted_turn vs original_turn']['familiar']
    ctrl=summary['paired']['charted_turn vs charted_duration_draw']['familiar']
    headline=(f"The charted geometric controller solved {q['a']}/{q['n']} familiar-task runs. "
              f"The original geometric actor solved {q['b']}/{q['n']}. The same charted motor "
              f"using source-duration timing solved {ctrl['b']}/{ctrl['n']}.")
    rows=''
    for k,parts in summary['outcomes'].items():
        row=f"<tr><th>{k.replace('_',' ')}</th>"
        for part in ('familiar','excluded'):
            d=parts[part];row+=f"<td>{d['success']} / {d['n']}</td><td>{d['plans_per_100_controls']:.2f}</td>"
        rows+=row+'</tr>'
    proof=''.join(f"<tr><th>{k.replace('_',' ')}</th><td>{v['guaranteed_min']:.3f} – {v['guaranteed_max']:.3f}</td>"
                  f"<td>{v['observed_min']:.3f} – {v['observed_max']:.3f}</td><td>{v['standardized_displacement_rms']:.4f}</td>"
                  f"<td>{v['timing_only_gradient_norm']:.4g}</td><td>{v['original_ACT_loss_gradient_norm']:.4g}</td></tr>" for k,v in audit.items())
    offline=''
    for label,r in source['results'].items():
        d=r['delta'];ci=np.array(r['paired_task_ci']);offline+=(f"<tr><th>{label.replace('_',' ')}</th><td>{r['episodes']}</td>"
            f"<td>{d[0]:+.4f}</td><td>{d[1]:+.4f}</td><td>{d[3]:+.4f} [{ci[0,3]:+.4f}, {ci[1,3]:+.4f}]</td><td>{d[4]:+.4f}</td></tr>")
    page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Train the geometry and the motor together</title>
<style>*{box-sizing:border-box}body{margin:42px auto;max-width:1120px;padding:0 20px;background:#f5f5ef;color:#193438;font:16px/1.55 system-ui}h1,h2{font:600 2.7rem/1.13 Georgia,serif}h2{font-size:1.75rem;margin-top:36px}p{max-width:84ch}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}img{width:100%;display:block}article{background:white;padding:10px;border:1px solid #c7d0c9;border-radius:4px}small{color:#475957}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:7px;border-bottom:1px solid #b9cbc4}.scroll{overflow:auto}input{width:55%}select{max-width:100%}canvas{background:white;max-width:100%;border:1px solid #c7d0c9}a{color:#056960}</style>
<h1>Can a robot learn the coordinates in which it chooses to replan?</h1><p>A frozen exterior camera produces 2,304 INERTIA features at every control. A learned, invertible change of coordinates feeds both the temporal transformer and the geometric turn detector. The mixer also receives the instruction, robot measurements and previous applied action. Ordered imitation and ACT decoder losses update the chart and motor together. The transformation begins as the identity, preserving every original command before training.</p>"""
    page+=f"<p><strong>{headline}</strong> Each motor training seed is paired at the same physical initialization across controllers.</p>"
    page+="""<h2>Compare real closed-loop trajectories</h2><p>Two fixed examples use task 0, initial state 9 and training seed 11. Each panel keeps its last available frame. The camera runs at 20 Hz and stores a film frame every eight controls.</p><select id=scene></select> <label>Control <input id=tick type=range min=0 value=0 step=1></label> <span id=t></span><main id=films></main>
<h2>One camera history in two coordinate systems</h2><p>Both curves use the identical observed frames from the charted robot above. The two-dimensional projection is fitted jointly to the two versions of this episode solely for display. The orange curve follows the learned chart. Teal follows the original standardized camera coordinates. The large dots mark the displayed control.</p><canvas id=plane width=640 height=310></canvas><div id=coverage></div>
<h2>Native completion and actual planning rate</h2><p>The 360 new robot runs and 360 archived comparators span 40 physical starts and three training seeds. The original comparator outcomes were available before this study. The 30 familiar instructions and ten LIBERO-10 instructions excluded from motor training are reported separately.</p>
<div class=scroll><table><tr><th>Actor and clock</th><th>Familiar solved</th><th>Plans / 100 controls</th><th>Excluded solved</th><th>Plans / 100 controls</th></tr>"""
    page+=rows+'</table></div>'
    page+="""<h2>What changed in the visual representation?</h2><p>Each of eighteen 128-coordinate blocks uses two smooth channel shears and bounded positive scale factors, sharing parameters across blocks. The first two blocks contain the original CLS coordinates and the remaining sixteen correspond to the spatial cells. Each shear has a closed-form inverse. Bounds below apply to all normalized inputs. Measured singular values come from 72 held validation cells per model. The last columns isolate gradients from boundary selection at fixed candidate costs and from ACT motor supervision.</p><div class=scroll><table><tr><th>Trained actor</th><th>Global singular-value bounds</th><th>Measured range</th><th>Change RMS</th><th>Timing gradient norm</th><th>ACT gradient norm</th></tr>"""+proof+'</table></div>'
    page+="""<h2>Remove the chart while holding the actor fixed</h2><p>These measurements use one midpoint per recorded expert episode, the same input history and the same decoder weights. Entries give chart minus identity. Negative action error indicates closer agreement with the demonstrated arm commands. Intervals resample named tasks, keeping all episodes and the three motor seeds together.</p><div class=scroll><table><tr><th>Expert histories / actor</th><th>Episodes</th><th>Visual bend change</th><th>Mixed bend change</th><th>Arm MAE change [95%]</th><th>Gripper mismatch change</th></tr>"""+offline+'</table></div>'
    page+='<p><a href="../summary.json">All native contrasts</a> · <a href="../chart_audit.json">Jacobian and gradient measurements</a> · <a href="../strong_protocol.json">Registered design</a> · <a href="../verified.json">Physical verification</a></p>'
    page+='<script>const examples='+json.dumps(examples,separators=(',',':')).replace('</','<\\/')+';</script>'
    page+="""<script>
const e=k=>document.getElementById(k),scene=e('scene'),tick=e('tick');for(const [i,v] of examples.entries()){let o=document.createElement('option');o.value=i;o.textContent=v.name;scene.append(o)}
function draw(){const ex=examples[+scene.value],t=+tick.value;e('t').textContent=t;e('films').replaceChildren();for(const [label,v] of Object.entries(ex.clips)){const a=document.createElement('article'),img=new Image(),h=document.createElement('strong'),small=document.createElement('small');const j=Math.max(0,v.ticks.findLastIndex(x=>x<=t));img.src=v.frames[j];img.alt=ex.name;h.textContent=label;small.textContent='Camera '+v.ticks[j]+' · most recent plan '+v.cuts.filter(x=>x<=t).at(-1)+' · '+(v.success?'goal reached':'goal incomplete');a.append(h,img,small);e('films').append(a)}
const v=ex.coords,all=[...v.raw,...v.chart],x=all.map(p=>p[0]),y=all.map(p=>p[1]),xl=Math.min(...x),yl=Math.min(...y),sx=570/Math.max(1e-8,Math.max(...x)-xl),sy=250/Math.max(1e-8,Math.max(...y)-yl),scale=Math.min(sx,sy),px=p=>[33+(p[0]-xl)*scale,277-(p[1]-yl)*scale],ctx=e('plane').getContext('2d');ctx.clearRect(0,0,640,310);for(const [raw,color] of [[v.raw,'#19766e'],[v.chart,'#db712c']]){ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.6;raw.forEach((r,j)=>{const p=px(r);j?ctx.lineTo(...p):ctx.moveTo(...p)});ctx.stroke();ctx.fillStyle=color;ctx.beginPath();ctx.arc(...px(raw[Math.min(t,raw.length-1)]),5,0,Math.PI*2);ctx.fill()}e('coverage').textContent='Displayed axes explain '+(100*v.variance).toFixed(1)+'% of standardized joint variance in this episode.'}
function reset(){tick.max=Math.max(...Object.values(examples[+scene.value].clips).map(v=>v.ticks.at(-1)));tick.value=0;draw()}scene.onchange=reset;tick.oninput=draw;reset()</script></html>"""
    folder=root/'report';folder.mkdir(exist_ok=True);(folder/'index.html').write_text(page)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
