"""Show one source-fitted decision plane of the full signed area statistic."""
import argparse,base64,io,json
from pathlib import Path
from PIL import Image
import numpy as np
from geometry import coordinates,read


def plane(root):
    with np.load(root/'models/frozen_11.npz') as m:
        area=coordinates(m['x'])['area']
        coeff=((area-m['mean_area']).T@m['coef_area'])/float(m['scale_area'])**2
    a=np.zeros((192,192));i,j=np.triu_indices(192,1);a[i,j]=coeff;a[j,i]=-coeff
    U,s,_=np.linalg.svd(a,full_matrices=False);u=U[:,0];v=u@a/s[0]
    return np.column_stack([u,v]),float(s[0]**2/(coeff@coeff))


def image(b):
    buf=io.BytesIO();Image.fromarray(b).save(buf,'WEBP',quality=82)
    return 'data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode()


def examples(root):
    axes,energy=plane(root);result=[]
    for part,src,features,start in [('source',root.parent/'recovery_credit/sensors.npz','source',60),
                                   ('fresh',root.parent/'recovery_replication/sensor_only.npz','fresh',0)]:
        rx=read(root/(part+'_decisions.json'));chosen=start
        with np.load(src) as data:rgb=data['rgb'][chosen];goal=str(data['instruction'][chosen])
        with np.load(root/(features+'_paths.npz')) as data:x=data['frozen_11'][chosen].astype('d')
        xy=(x-x[:1])@axes;length=np.linalg.norm(np.diff(x,axis=0),axis=-1).sum()
        a=np.sum(xy[:-1,0]*xy[1:,1]-xy[:-1,1]*xy[1:,0])/(2*length**2) if length>1e-8 else 0.
        result.append(dict(id=rx['ids'][chosen],instruction=goal,part=part,
            rgb=[image(frame) for frame in rgb],xy=xy.tolist(),area=a,energy=energy,
            predicted=rx['models']['frozen_area']['prediction'][chosen]))
    return result


def render(root):
    actual=read(root/'fresh_results.json');past=read(root/'source_results.json');films=examples(root)
    out=''
    for source,part in [('Historical',past),('Fresh',actual)]:
        r=part['regions']['all']
        out+=f"<h3>{source} · {r['n']} paired branches</h3><p>Always carry {r['carry']}, always recover {r['recovery']}, "
        out+=f"best possible with both outcomes known {r['oracle']}. The actions differ in final success on {r['discordant']} prefixes.</p>"
        out+='<div class=scroll><table><tr><th>Frozen ACT feature</th><th>Goals</th><th>Calls</th><th>Random, all cases</th><th>Random, within instruction and perturbation</th><th>Goals at source median</th><th>Median-rule calls</th></tr>'
        for name in ('current','chord','area','chord_area','turn','ordered'):
            a=r['models']['frozen_'+name]['positive'];m=r['models']['frozen_'+name]['source_median']
            out+=f"<tr><th>{name.replace('_',' + ')}</th><td>{a['goals']}</td><td>{a['calls']}</td><td>{a['uniform_exact_call_expected_goals']:.1f}</td><td>{a['within_instruction_perturbation_expected_goals']:.1f}</td><td>{m['goals']}</td><td>{m['calls']}</td></tr>"
        out+='</table></div>'
    q=actual['contrasts']['all']['frozen_area_vs_ordered']['positive']
    page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Does the path inside a motion segment predict recovery value?</title>
<style>*{box-sizing:border-box}body{margin:44px auto;max-width:1040px;padding:0 20px;font:16px/1.55 system-ui;background:#f7f6ef;color:#183435}h1,h2,h3{font:600 2.5rem/1.13 Georgia,serif}h2{font-size:1.75rem}h3{font-size:1.3rem}p{max-width:82ch}.two{display:grid;grid-template-columns:minmax(190px,1fr) 2fr;align-items:center;gap:16px}.two>*{width:100%;background:white}input{width:60%}canvas{background:#fff}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #b8cbc3;padding:7px;text-align:left}a{color:#04675c}@media(max-width:600px){.two{grid-template-columns:1fr}}</style>
<h1>Does the path inside a motion segment predict recovery value?</h1><p>A robot may move through a loop and finish near its starting state. A displacement records where it ended. The signed area also records which way it traveled in every coordinate plane. We ask whether that information helps choose between continuing to carry an object and attempting recovery. The target is the difference in actual native task completion between those two actions from the same physical prefix.</p>
<h2>Nine successive camera-conditioned states</h2><p>Each state comes from its own twelve-observation window of exterior camera, instruction, measured robot state and previous commands. None can see the next observation. The display shows one oriented plane learned from the original 60 calibration examples. The complete area predictor uses all 18,336 coordinate planes; the displayed plane is its strongest signed component. The dashed segment closes the path at its starting point.</p>
<select id=scene></select><label> Observation <input id=time type=range min=0 max=19 value=19> <span id=counter></span></label><p id=title></p><div class=two><img id=frame alt="Native exterior camera"><canvas id=plane width=660 height=340></canvas></div><p id=readout></p>
<h2>Paired whole-task outcomes</h2><p>Every readout uses the same 60 source utility labels, ridge penalty and three motor seeds. A positive predicted benefit triggers recovery. A second rule uses the median calibration prediction. Random expectation holds the number of recoveries fixed within the cohort.</p>"""
    page+=out+f"<p>On fresh cases, the positive-utility area rule had {q['wins']} unique wins and {q['losses']} unique losses against all nine ordered states. Its task-averaged success change was {q['task_delta']*100:+.1f} percentage points, with a task-resampled 95% interval [{q['task_interval'][0]*100:+.1f}, {q['task_interval'][1]*100:+.1f}]. The two rules can spend different numbers of recovery calls.</p>"
    page+='<p><a href="../protocol.json">Frozen design</a> · <a href="../source_results.json">Complete historical evidence</a> · <a href="../fresh_results.json">Fresh evidence, including instruction-excluded results</a> · <a href="../algebra.json">Area identities</a> · <a href="../verified.json">Physical decision locks</a></p>'
    page+='<script>const sources='+json.dumps(films,separators=(',',':')).replace('</','<\\/')+';</script>'
    page+="""<script>
const e=k=>document.getElementById(k),scene=e('scene'),time=e('time');for(const [i,a] of sources.entries()){const o=document.createElement('option');o.textContent=a.part+' · '+a.id;o.value=i;scene.append(o)}
function draw(){const a=sources[+scene.value],t=+time.value;e('counter').textContent=t+1;e('frame').src=a.rgb[t];e('title').textContent=a.instruction;const c=e('plane').getContext('2d'),xy=a.xy,x=xy.map(v=>v[0]),y=xy.map(v=>v[1]),xmin=Math.min(...x),ymin=Math.min(...y),scale=Math.min(535/Math.max(1e-8,Math.max(...x)-xmin),245/Math.max(1e-8,Math.max(...y)-ymin)),point=v=>[50+(v[0]-xmin)*scale,285-(v[1]-ymin)*scale];c.clearRect(0,0,660,340);
const n=Math.max(0,t-10);if(n){const p=xy.slice(0,n).map(point);c.beginPath();p.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.strokeStyle='#196d63';c.lineWidth=3;c.stroke();c.setLineDash([6,4]);c.lineTo(...p[0]);c.strokeStyle='#9c592f';c.stroke();c.setLineDash([]);c.closePath();c.fillStyle='rgba(10,122,110,.12)';c.fill();p.forEach(([x,y],i)=>{c.beginPath();c.arc(x,y,i===n-1?6:3,0,Math.PI*2);c.fillStyle=i===n-1?'#b86030':'#196d63';c.fill();c.fillStyle='#193b3b';c.fillText(i+1,x+8,y-5)})}
e('readout').textContent=(n?'Visible path states '+n+'/9. ':'The first full history becomes available at observation 12. ')+(t===19?'Signed area on this projection: '+a.area.toFixed(5)+'. Three-seed predicted recovery advantage: '+a.predicted.toFixed(3)+'. ':'')+'This plane accounts for '+(100*a.energy).toFixed(1)+'% of the squared source readout weight.'}
scene.onchange=()=>{time.value=19;draw()};time.oninput=draw;draw()</script></html>"""
    folder=root/'report';folder.mkdir(exist_ok=True);(folder/'index.html').write_text(page)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
