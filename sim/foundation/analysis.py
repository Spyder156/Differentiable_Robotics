"""Summarize physically paired OpenPI starts and display their native camera histories."""
import argparse
import base64
from collections import defaultdict
from html import escape
from io import BytesIO
import json
from math import comb
from pathlib import Path

import numpy as np
from PIL import Image

ARMS = ['fixed10','fixed8','geometry','free','gripper']


def publish(path, content):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(content)
    temporary.replace(path)


def binom_p(w, l):
    n = w+l
    return min(1., 2 * sum(comb(n,i) for i in range(min(w,l)+1))/2**n)


def paired(rows, reference='fixed8'):
    metrics = {}
    rng = np.random.default_rng(20261225)
    for arm in ARMS:
        delta = np.asarray([int(r[arm]['success'])-int(r[reference]['success']) for r in rows])
        wins, losses = int((delta>0).sum()), int((delta<0).sum())
        clusters = defaultdict(list)
        for d,r in zip(delta, rows):
            clusters[r[arm]['suite'],r[arm]['task']].append(d)
        ci = None
        if len(clusters)>1:
            groups = list(clusters.values())
            sums, sizes = np.asarray([sum(g) for g in groups]), np.asarray([len(g) for g in groups])
            ids = rng.integers(len(groups),size=(20000,len(groups)))
            ci = np.quantile(sums[ids].sum(1)/sizes[ids].sum(1),[.025,.975]).tolist()
        # Rollout length includes every failed attempt through its suite horizon.
        steps = [r[arm]['steps'] - r[reference]['steps'] for r in rows]
        calls = [r[arm]['calls'] - r[reference]['calls'] for r in rows]
        common_success = [r[arm]['steps'] - r[reference]['steps'] for r in rows
                          if r[arm]['success'] and r[reference]['success']]
        metrics[arm] = dict(successes=sum(r[arm]['success'] for r in rows), paired_wins=wins, paired_losses=losses,
                            paired_delta_steps_mean=float(np.mean(steps)) if steps else None,
                            paired_delta_planner_calls_mean=float(np.mean(calls)) if calls else None,
                            common_success_n=len(common_success),
                            common_success_delta_steps_median=float(np.median(common_success)) if common_success else None,
                            paired_delta=float(np.mean(delta)) if len(delta) else None, delta_ci_task_bootstrap=ci,
                            exact_mcnemar=binom_p(wins,losses), calls=sum(r[arm]['calls'] for r in rows),
                            steps=sum(r[arm]['steps'] for r in rows))
    return metrics


def encoded(rgb):
    buf=BytesIO()
    Image.fromarray(rgb).save(buf,format='JPEG',quality=78)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()


def viewer(panel, root, out, metrics):
    def key(row):
        r=row['fixed8']
        return (r['suite'],r['task'],r['init'])
    ordered=sorted(panel,key=key)
    selected={}
    for reference,name in [('fixed8','fixed eight'),('free','the free clock')]:
        for sign,description in [(1,'geometry alone solves'),(-1,'geometry times out')]:
            subset=[r for r in ordered if int(r['geometry']['success'])-int(r[reference]['success'])==sign]
            if subset:
                row=subset[0]
                selected.setdefault(key(row),[row,[]])[1].append(f'{description} versus {name}')
    ties=[r for r in ordered if r['geometry']['success']==r['fixed8']['success']==r['free']['success']]
    if ties:
        row=ties[0]
        selected.setdefault(key(row),[row,[]])[1].append('all three clocks tie')
    examples=[]
    for row,reasons in selected.values():
        rec={}
        for arm in ARMS:
            r=row[arm]
            file=root/'native'/('wave1' if r['init']==13 else 'wave2')/arm/r['trace']
            with np.load(file) as d:
                rec[arm]=dict(success=r['success'],steps=r['steps'],cut=r['cut_steps'],
                              frames=d['frame_steps'].tolist(),cam=[encoded(x) for x in d['rgb']],
                              wrist=[encoded(x) for x in d['wrist']])
        examples.append(dict(name=row['fixed8']['instruction'],init=row['fixed8']['init'],reason=', '.join(reasons),record=rec))
    names = ['Fixed 10','Fixed 8','Geometry','Free clock','Gripper']
    header = '<tr><th>Condition</th>'+''.join('<th>'+name+'</th>' for name in names)+'</tr>'
    def table_line(label, successes, count):
        cells=''.join(f'<td>{successes[arm]}/{count}</td>' for arm in ARMS)
        return f'<tr><th>{escape(label)}</th>{cells}</tr>'
    overview = table_line('All completed starts',{arm:metrics['overall'][arm]['successes'] for arm in ARMS},len(panel))
    runtime_cells=''.join(f'<td>{metrics["runtime"][arm]["wall_ms_per_control"]:.1f}</td>' for arm in ARMS)
    overview+='<tr><th>Rollout ms per control</th>'+runtime_cells+'</tr>'
    detail = ''.join(table_line(f"{row['suite']} · {row['instruction']}",row['successes'],row['n'])
                     for row in metrics['tasks'])
    scores = '<h2>Native tasks solved</h2><div class="scroll"><table>'+header+overview+'</table></div>'
    scores += '<details><summary>Inspect every instruction</summary><div class="scroll"><table>'+header+detail+'</table></div></details>'
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Transfer of learned visual clocks to π0.5-LIBERO</title><style>
    table{border-collapse:collapse;background:#fff;width:100%;font-size:.86rem}th,td{text-align:left;padding:.5rem;border-bottom:1px solid #cbd4d7}details{margin:1rem 0}.scroll{overflow-x:auto}body{font:16px/1.5 system-ui;color:#152638;background:#f1f4f6;max-width:1050px;margin:2rem auto;padding:0 1rem}h1{font-size:2rem;line-height:1.16}article{display:grid;grid-template-columns:11rem repeat(2,minmax(72px,150px)) 1fr;align-items:center;background:white;margin:.4rem auto;gap:1rem;padding:.6rem}img{width:100%;border-radius:.25rem}label{display:block;margin:.7rem 0}input{width:min(500px,70%)}small{display:block}button,select{font:inherit}h2{font-size:1.15rem;margin-bottom:.25rem}footer{font-size:.85rem;margin:1.2rem 0} @media(max-width:650px){article{grid-template-columns:5rem repeat(2,1fr);gap:.4rem}article small{grid-column:1/-1}}</style>
    <h1>Transfer of learned visual clocks to π0.5-LIBERO</h1><p>Five controllers start from identical native LIBERO scenes. They share the released action model and receive the same flow noise at corresponding plan calls. Use the slider to follow both cameras at the same simulator step.</p>
    SCORETABLE<h2>Matched trajectories</h2><label>Episode <select id="task"></select></label><label>Simulator step <input id="t" type="range" min="0" step="1" value="0"> <b id="tick"></b></label><main id="rows"></main>
    <footer>The two images show the external and wrist cameras. Each frame is the most recent recording at the selected time. Completed episodes hold the terminal frame. The strip shows genuine plan calls over native control time. Cases include the first sorted geometry win and loss against fixed eight and the free clock when available, plus the first tie.</footer><script>
    const episodes=DATA, labels={fixed10:'Fixed 10',fixed8:'Fixed 8',geometry:'Geometry',free:'Free clock',gripper:'Gripper'};
    const task=document.querySelector('#task'),t=document.querySelector('#t'),rows=document.querySelector('#rows');
    episodes.forEach((e,i)=>task.add(new Option(e.name+' · start '+e.init+' · '+e.reason,i)));
    function render(){rows.replaceChildren();const ep=episodes[+task.value];t.max=Math.max(...Object.values(ep.record).map(x=>x.steps));const time=+t.value;document.querySelector('#tick').textContent=time;
    for(const [arm,r] of Object.entries(ep.record)){let k=0;while(k+1<r.frames.length&&r.frames[k+1]<=time)k++;let d=document.createElement('article');let h=document.createElement('b');h.textContent=labels[arm];d.append(h);for(const camera of ['cam','wrist']){const img=document.createElement('img');img.src=r[camera][k];img.alt=camera+' at step '+r.frames[k];d.append(img)}let s=document.createElement('small');let last=r.cut.filter(x=>x<=time);s.textContent=(time>=r.steps?(r.success?'Goal reached':'Horizon reached'):'Executing')+' · frame '+r.frames[k]+' · '+last.length+' plan calls · last launch '+last.at(-1);let bar=document.createElement('canvas');bar.width=320;bar.height=18;bar.style.cssText='display:block;width:100%;height:18px;margin-top:5px';let cx=bar.getContext('2d'),scale=320/Number(t.max);cx.fillStyle='#d5dde0';cx.fillRect(0,6,320,6);r.cut.forEach((x,i)=>{let end=i+1<r.cut.length?r.cut[i+1]:r.steps;cx.fillStyle=i%2?'#176865':'#62a997';cx.fillRect(x*scale,4,Math.max(1,(end-x)*scale-1),10)});cx.fillStyle='#172b32';cx.fillRect(Math.min(318,time*scale),0,2,18);s.append(bar);d.append(s);rows.append(d)}}
    task.onchange=()=>{t.value=0;render()};t.oninput=render;if(episodes.length)render();</script></html>"""
    publish(out/'viewer.html', html.replace('SCORETABLE',scores).replace('const episodes=DATA','const episodes='+json.dumps(examples).replace('</','<\\/')))


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--viewer',action='store_true')
    args=p.parse_args();root=args.root;out=root/'analysis';out.mkdir(exist_ok=True)
    records=defaultdict(dict)
    val=[]
    latencies = defaultdict(list)
    for file in sorted((root/'native').glob('*/*/*.json')):
        r=json.loads(file.read_text())
        with np.load(file.with_suffix('.npz')) as tr:
            # Exclude the first planner request of each episode from the steady estimate.
            latencies[r['arm']].extend(tr['latency_s'][1:].tolist())
        if '/validation/' in file.as_posix(): val.append(r)
        else: records[r['suite'],r['task'],r['init']][r['arm']]=r
    paired_rows=[r for r in records.values() if set(r)==set(ARMS)]
    for r in paired_rows:
        for field in ['initial_sim_sha256','initial_camera_proprio_sha256','lock_sha256']:
            if len({arm[field] for arm in r.values()})!=1: raise ValueError(f'Mismatched {field}')
    metrics={'completed':len(paired_rows),'started':len(records),'validation':{k:[r[k] for r in val] for k in ['task','success','steps']},
             'overall':paired(paired_rows),'subgroups':{}}
    metrics['runtime'] = {}
    for arm in ARMS:
        runs = [row[arm] for row in paired_rows]
        seconds = sum(row['seconds'] for row in runs)
        steps = sum(row['steps'] for row in runs)
        if steps:
            metrics['runtime'][arm]=dict(seconds=seconds,steps=steps,wall_ms_per_control=1000*seconds/steps)
    metrics['runtime_note']='Warm prospective rollout wall clock from first observation through terminal trace compression. Includes camera rendering, simulation, planning, clock inference and local transport. Excludes environment construction and reset.'
    for suite in ['10','spatial','object','goal']:
        subset=[r for r in paired_rows if r['fixed8']['suite']==suite]
        if subset: metrics['subgroups'][suite]=dict(n=len(subset),arms=paired(subset))
    for init in [13,39]:
        subset=[r for r in paired_rows if r['fixed8']['init']==init]
        if subset: metrics['subgroups'][f'init{init}']=dict(n=len(subset),arms=paired(subset))
    tasks = defaultdict(list)
    for row in paired_rows:
        tasks[row['geometry']['suite'],row['geometry']['task']].append(row)
    metrics['tasks'] = [dict(suite=suite,task=number,instruction=group[0]['geometry']['instruction'],
                             n=len(group),successes={arm:sum(r[arm]['success'] for r in group) for arm in ARMS})
                        for (suite,number),group in sorted(tasks.items())]
    metrics['steady_planner_latency_ms'] = {arm:dict(n=len(x),median=float(1000*np.median(x)),
        p90=float(1000*np.quantile(x,.90))) for arm,x in latencies.items() if x}
    families = {'all':paired_rows,
                'long':[r for r in paired_rows if r['geometry']['suite']=='10'],
                'familiar':[r for r in paired_rows if r['geometry']['suite']!='10']}
    metrics['geometry_minus_free'] = {key:dict(n=len(subset), **paired(subset, 'free')['geometry'])
                                      for key,subset in families.items()}
    metrics['geometry_minus_free_note'] = 'Secondary on registered arms. Positive success difference favors geometry. Exact paired test uses discordant starts; percentile intervals resample entire instruction clusters.'
    publish(out/'metrics.json', json.dumps(metrics,indent=2))
    if paired_rows and args.viewer:viewer(paired_rows,root,out,metrics)
    print('Validation',sum(r['success'] for r in val),'/',len(val),'paired',len(paired_rows),
          {arm:int(m['successes']) for arm,m in metrics['overall'].items()})


if __name__=='__main__':main()
