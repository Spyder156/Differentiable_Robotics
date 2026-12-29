"""Build a small offline film and numerical report from the verified native archive."""
import argparse,html,json
from collections import defaultdict
from pathlib import Path
from PIL import Image
import numpy as np

def tasks_table(root):
    modes = {
        'reference_fixed6': 'Fixed motor',
        'visible_turn_learned': 'Turn magnitude',
        'visible_direct_learned': 'Direct',
        'visible_signed_learned': 'Signed error',
        'visible_signed_no_alignment': 'Alignment removed',
        'visible_signed_duration': 'Source timing',
    }
    matrix = json.loads((root/'case_matrix.json').read_text())
    tasks = defaultdict(dict)
    goals = {}
    for mode in modes:
        for case in matrix[mode]:
            key = (case['suite'], case['task'])
            tasks[key].setdefault(mode, []).append(case['success'])
            goals[key] = case['goal']
    rows = []
    for (suite, task), scores in sorted(tasks.items()):
        assert all(len(scores[mode]) == 6 for mode in modes)
        goal = html.escape(goals[suite, task].replace('_', ' '))
        cells = ''.join(f'<td>{sum(scores[mode])}/6</td>' for mode in modes)
        rows.append(f'<tr><th>{html.escape(suite)} · {task}</th><td>{goal}</td>{cells}</tr>')
    title = ''.join(f'<th>{v}</th>' for v in modes.values())
    return ('<details><summary>Inspect the 40 instructions individually</summary>'
            '<p>Each cell combines the same two physical starts and three motor seeds. '
            'The last two columns reuse the signed actor’s exact weights. '
            'The full episode matrix includes all timing controls, planner counts and native goals.</p>'
            '<div style="overflow:auto"><table><tr><th>Suite / ID</th><th>Goal</th>'
            +title+'</tr>'+''.join(rows)+'</table></div>'
            '<p><a href="../case_matrix.json">Open the complete episode matrix</a></p></details>')

def render(root):
    data=json.loads((root/'summary.json').read_text());spec=json.loads((root/'protocol.json').read_text())
    report=root/'report';report.mkdir(exist_ok=True)
    assets=report/'frames';assets.mkdir(exist_ok=True)
    names={'reference_fixed6':'Original fixed-six motor','visible_turn_learned':'Plan + turn magnitude',
           'blind_turn_learned':'Age + turn magnitude','visible_direct_learned':'Plan + direct score',
           'blind_direct_learned':'Age + direct score','visible_signed_learned':'Plan + directional prediction error',
           'visible_signed_no_alignment':'Same weights, turn alignment removed','visible_signed_duration':'Same weights, source duration',
           'visible_signed_fixed6':'Same weights, fixed six'}
    rows=[]
    for name,label in names.items():
        row=data['outcomes'][name];n=row['all'];spans=np.array(n['spans']);counts=' · '.join(str(int(i)) for i in spans)
        rows.append(f"<tr><th>{html.escape(label)}</th><td>{row['familiar']['success']} / {row['familiar']['n']}</td><td>{row['unseen']['success']} / {row['unseen']['n']}</td><td>{100*n['calls']/n['steps']:.2f}</td><td>{counts}</td></tr>")
    comparisons=[]
    for condition,groups in data['paired'].items():
        if condition not in ('visible_turn_learned vs blind_turn_learned','visible_direct_learned vs blind_direct_learned','visible_signed_learned vs visible_turn_learned','visible_signed_learned vs visible_signed_no_alignment','visible_signed_learned vs visible_signed_duration'):continue
        desc=' vs '.join(names.get(k,k) for k in condition.split(' vs '));cells=[]
        for part in ('familiar','unseen'):
            v=groups[part];cells.append(f"<td>{100*v['delta']:+.1f} [{100*v['lo']:+.1f}, {100*v['hi']:+.1f}]</td>")
        comparisons.append('<tr><th>'+html.escape(desc)+'</th>'+''.join(cells)+'</tr>')
    movies={}
    for suite in ['object','10']:
        clips={}
        for arm,mode in [('visible_signed','learned'),('visible_turn','learned'),('visible_direct','learned'),('blind_turn','learned'),('visible_signed','no_alignment'),('reference','fixed6')]:
            key=f'{arm}_{mode}';folder=root/'native'/f'{arm}_11_{mode}';src=folder/f'{suite}_t00_i19.npz'
            with np.load(src) as z:
                filenames=[]
                for tick,img in zip(z['frames'],z['rgb']):
                    name=f'{suite}_{key}_{int(tick):03}.webp';Image.fromarray(img).save(assets/name,'WEBP',quality=78);filenames.append('frames/'+name)
                clips[key]=dict(frames=filenames,ticks=z['frames'].tolist(),launches=z['launch'].tolist(),
                                instruction=str(z['task_name']),solved=bool(z['success']),steps=int(z['steps']),start=str(z['start'][0])[:15])
                if key=="visible_signed_learned":
                    realized=2*z['turn'];quadrature=2*z['alignment_removed'];residual=2*z['expected_residual']
                    expected=np.sqrt(np.maximum(quadrature**2-realized**2,0))
                    dot=(quadrature**2-residual**2)/2
                    cosine=np.divide(dot,expected*realized,out=np.zeros_like(dot),where=expected*realized>1.e-8).clip(-1,1)
                    clips[key]["geometry"]=[dict(t=int(t),age=int(a),k=float(k),e=float(e),cos=float(c),p=float(p),cut=bool(cut))
                       for t,a,k,e,c,p,cut in zip(z['check_ticks'],z['active_age'],realized,expected,cosine,z['hazard'],z['selected'])]
        assert len({v['start'] for v in clips.values()})==1;movies[suite]=clips
    css="body{max-width:1080px;margin:45px auto;padding:0 20px;background:#faf9f5;color:#142f32;font:16px/1.55 system-ui}h1{font: bold 42px/1.1 Georgia,serif;max-width:840px}h2{margin-top:36px}figure{margin:0}img{width:100%;image-rendering:auto}table{border-collapse:collapse;width:100%}td,th{text-align:left;border-bottom:1px solid #c8d7d2;padding:8px}td{font-variant-numeric:tabular-nums}.panel{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:13px}.flow{padding:14px;background:#e8f0eb}small{color:#3c5552}input{width:58%}select{padding:5px}"
    heading="<h1>When a robot can read its current plan, does it know when to replace it?</h1><p>One actor may benefit from seeing a missed grasp in the current image. Another may benefit from knowing which commands are already coming. This study separates those possibilities in native LIBERO manipulations.</p>"
    paired = data['paired']['visible_signed_learned vs visible_signed_duration']['familiar']
    actual = data['outcomes']['visible_signed_learned']['unseen']
    heading += (f"<p><strong>On {paired['paired']} familiar-task runs, the signed-turn actor solved "
                f"{paired['a']}. Its identical motor solved {paired['b']} with refresh times drawn "
                f"from demonstration-validation frequencies.</strong> The paired comparison had "
                f"{paired['wins']} wins and {paired['losses']} losses for signed timing. "
                f"The signed actor solved {actual['success']} of {actual['n']} runs on instructions "
                "excluded from motor training.</p>")
    architecture="<div class='flow'><b>At block start</b> · exterior RGB + instruction + robot history → 10 ordered commands<br><b>While the plan executes</b> · observed prefix + age + remaining commands → 2,304-dimensional path → refresh probability<br><b>At a refresh</b> · the decoder issues a new ordered sequence from the same enriched path</div><p>The visible and blind models see the same command slots and age. The blind model hides the command values. The signed model forecasts the full signed change of tangent from seven preceding observations, then compares that forecast to the observed eight-frame turn. All five models train this predictor. Removing the directional alignment at inference preserves both lengths.</p>"
    film="<h2>Two registered physical starts</h2><p>These are seed 11, task 0, initialization 19 in the object and LIBERO-10 suites. Every actor receives the same initial scene. Move the control to compare the actual camera views at the same time; shorter episodes hold their last recorded view.</p><label>Task <select id='scene'><option value='object'>Object task</option><option value='10'>LIBERO-10 task</option></select></label> <label>Native tick <input id='time' type='range' min='0' value='0' step='8'></label> <span id='tick'></span> <button id='jump' type='button'>First timing difference</button><p id='goal'></p><div id='films' class='panel'></div>"
    film+="<h3>Expected and observed turns at the most recent timing decision</h3><p>The two vectors define a plane even though the model works in 2,304 dimensions. Their lengths and angle below are recovered from the actual rollout. The previous observation predicted the blue vector. The latest observation supplied the orange vector.</p><canvas id='plane' width='480' height='175' aria-label='Measured expected and actual turn vectors'></canvas><div id='decision'></div>"
    table="<h2>Native task completion</h2><p>Each domain aggregates 3 training seeds, 2 initializations and either 30 familiar or 10 demonstration-excluded instructions. Each complete 12-control block issues two plans. The reported call rate also includes terminal partial blocks.</p><table><tr><th>Controller</th><th>Familiar solved</th><th>Excluded solved</th><th>Plans / 100 ticks</th><th>First span 2 · 4 · 6 · 8 · 10</th></tr>"+''.join(rows)+"</table><h2>Paired success change</h2><p>Percentage points, with 95% paired intervals resampling complete instructions. Seeds and physical starts stay together inside their task.</p><table><tr><th>Comparison</th><th>Familiar</th><th>Excluded</th></tr>"+''.join(comparisons)+'</table>'
    table+=tasks_table(root)
    table+=("<details><summary>What the camera and policy saw during training</summary><p>"
            "The inherited INERTIA v1c camera trained on 1,314 familiar demonstrations, which include "
            "the 131 later used for motor validation. Its gradient updates excluded all 379 "
            "LIBERO-10 demonstrations. Earlier representation diagnostics had inspected some "
            "LIBERO-10 trajectories. The new timing and motor heads trained on 1,183 demonstrations "
            "from the 30 familiar tasks. Training images and robot states follow expert commands. "
            "The motor supplies its own predicted plan for the timing decision. During deployment "
            "the simulator executes the selected commands and supplies the resulting observations. "
            "Source demonstrations are recorded at 10 Hz and native control runs at 20 Hz. "
            "The timing budget matches command counts across the two settings.</p></details>")
    source=root/'source_mechanism.json'
    if source.exists():
        experiment=json.loads(source.read_text());metrics=experiment['results']
        table+=f"<h2>What does the timing rule read from the plan?</h2><p>{experiment['matched']} matched source-validation blocks retained their original images, measured state, motor predictions and imitation target. Only the commands supplied to the timing rule changed. A donor comes from another validation episode of the same task and progress quartile. Total variation measures how far the distribution over five launch times moved; zero means it stayed identical.</p><table><tr><th>Controller</th><th>Donor plan, timing TV</th><th>Reverse suffix, timing TV</th><th>Donor change in ordered loss</th><th>Native/offline timing matches</th></tr>"
        for arm,row in metrics.items():
            m=row['mean'];stats=row['parity']
            table+=f"<tr><th>{html.escape(names[arm+'_learned'])}</th><td>{m[1]:.4f}</td><td>{m[2]:.4f}</td><td>{m[3]:+.5f}</td><td>{stats['cut_matches']} / {stats['blocks']}</td></tr>"
        table+="</table><p><a href='../source_mechanism.json'>Source intervals, timing-only gradients and runtime parity</a> · <a href='../source/plan_swap_protocol.json'>Plan-swap registration</a></p>"
    mech=root/'directional_mechanism.json'
    if mech.exists():
        z=json.loads(mech.read_text())['panels']['all'];after=z['after'].get('8')
        table+=f"<h2>Did directional agreement change the movement?</h2><p>Holding the trained signed actor and its random draws fixed, removing the alignment term changed the schedule on {z['changed_schedules']} of {z['episodes']} physical episodes. Applying both rules to the states visited by the signed policy changed {z['directional_disagreements_on_signed_policy_states']} of {z['optional_opportunities']} optional decisions.</p>"
        if after:table+=f"<p>Eight ticks after the first scheduling disagreement, the median hand separation was {after['median_hand_mm']:.2f} mm and the median aperture separation was {after['median_aperture_mm']:.2f} mm. There were {after['n']} pairs still active at that point. The initial command prefix was identical in {z['identical_command_prefix']} of the {z['changed_schedules']} schedule-discordant runs.</p>"
        table+="<p><a href='../directional_mechanism.json'>Per-episode directional measurements</a></p>"
    ep=root/'event_anticipation/results.json'
    if ep.exists():
        studies=json.loads(ep.read_text())['comparisons']
        table+="<h2>Did the signed gate anticipate a physical event?</h2><p>At an optional decision before the first target grasp or lift, the question is whether the event begins one to four native controls later (0.05–0.20 seconds). The age-only comparator sees exactly the same at-risk moments and uniform draws. All events occur under the executed policy, so a refresh can itself change whether the object is grasped. A hit means a refresh at a positive opportunity; false triggers are refreshes with four observed event-free controls. Event coverage credits each first event at most once.</p><table><tr><th>Domain / first event</th><th>Events / eligible episodes</th><th>Learned vs age hits / positives</th><th>Learned vs age false / negatives</th><th>Events covered, learned / age</th><th>Censored</th><th>Tasks with both classes</th></tr>"
        for k,label in [('grasp','grasp'),('lift','held lift ≥25 mm')]:
            for part in ('familiar','unseen'):
                v=studies['visible_signed_'+k]['summary'][part]
                table+=f"<tr><th>{part} · {label}</th><td>{v['events']} / {v['eligible']}</td><td>{v['learned_hits']} vs {v['null_hits']} / {v['positive']}</td><td>{v['learned_false']} vs {v['null_false']} / {v['negative']}</td><td>{v['learned_covered']} / {v['null_covered']}</td><td>{v['censored']}</td><td>{v['discrimination_tasks']}</td></tr>"
        table+="</table><p><a href='../event_anticipation/results.json'>All five gates, per-task coverage, precision and AUROC</a> · <a href='../event_anticipation/protocol.json'>Prospective event definition and censoring</a></p>"
    js="""const e=k=>document.getElementById(k);function draw(){const g=movies[e('scene').value],t=Number(e('time').value);e('time').max=Math.max(...Object.values(g).map(v=>v.ticks.at(-1)));e('tick').textContent=t;e('films').replaceChildren();e('goal').textContent=Object.values(g)[0].instruction;for(const [name,v] of Object.entries(g)){const ix=Math.max(0,v.ticks.findLastIndex(x=>x<=t)),fig=document.createElement('figure'),im=new Image(),cap=document.createElement('figcaption'),line=document.createElement('small');im.src=v.frames[ix];im.alt=v.instruction;cap.textContent=names[name];line.textContent='tick '+v.ticks[ix]+' · most recent plan '+v.launches.filter(x=>x<=Math.min(t,v.steps-1)).at(-1)+' · '+(v.solved?'goal reached':'goal incomplete');fig.append(im,cap,line);e('films').append(fig)}}e('scene').onchange=()=>{e('time').value=0;draw()};e('time').oninput=draw;draw()"""
    js+=""";e('jump').onclick=()=>{const clips=movies[e('scene').value],a=clips.visible_signed_learned,b=clips.visible_signed_no_alignment,n=Math.min(a.steps,b.steps),sa=new Set(a.launches),sb=new Set(b.launches),t=[...new Set([...sa,...sb])].filter(x=>x<n&&sa.has(x)!==sb.has(x)).sort((u,v)=>u-v)[0];if(t===undefined){e('decision').textContent='The two recorded scheduling rules agreed until the shorter episode ended.';return}e('time').value=Math.ceil(t/8)*8;draw();plane();e('decision').textContent+=' · first different launch at tick '+t};function plane(){const ticks=movies[e('scene').value].visible_signed_learned.geometry,t=Number(e('time').value),v=ticks.findLast(q=>q.t<=t),ctx=e('plane').getContext('2d');ctx.clearRect(0,0,480,175);if(!v){e('decision').textContent='At initialization the actor issues its first plan.';return}const scale=115/Math.max(1,v.k,v.e),ox=190,oy=150;function arrow(x,y,color,label){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(ox,oy);ctx.lineTo(x,y);ctx.stroke();const a=Math.atan2(y-oy,x-ox);ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-10*Math.cos(a-.43),y-10*Math.sin(a-.43));ctx.lineTo(x-10*Math.cos(a+.43),y-10*Math.sin(a+.43));ctx.fill();ctx.font='15px system-ui';ctx.fillText(label,x+5,y-4)}arrow(ox+scale*v.e,oy,'#146b8c','expected');arrow(ox+scale*v.k*v.cos,oy-scale*v.k*Math.sqrt(Math.max(0,1-v.cos*v.cos)),'#b44b22','observed');const angle=v.e*v.k>1e-8?Math.round(Math.acos(v.cos)*180/Math.PI)+'°':'undefined at zero length';e('decision').textContent='Decision tick '+v.t+' · plan age '+v.age+' · angle '+angle+' · estimated refresh probability '+v.p.toFixed(3)+' · '+(v.cut?'new plan issued':'held plan continued')+(v.age===10?' (mandatory age-ten refresh)':'')}e('scene').addEventListener('change',plane);e('time').addEventListener('input',plane);plane();"""
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Plan-conditioned motion timing</title><style>'+css+'</style><body>'+heading+architecture+film+table
    doc+="<p><a href='../summary.json'>Complete paired estimates</a> · <a href='../protocol.json'>Prospective cohort and protocol</a> · <a href='../verified.json'>Verification receipt</a></p><script>const movies="+json.dumps(movies)+";const names="+json.dumps(names)+";"+js+"</script></body></html>"
    (report/'index.html').write_text(doc)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)

