"""Paired nominal physics estimates, prediction support, actual clock costs and offline footage."""
import collections
import html
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from native_mirror import H,save,sha

Q=H/'queue_clock'
R=Q/'qualified'
SEEDS=(11,22,33)
METHODS=('fixed10','signed','direct','donor')


def read(p):return json.loads(p.read_text())


def tag(method,seed):return method if method=='fixed10' else f'{method}_{seed}'


def section(r,name):
    return name=='all' or (r['suite']=='10' if name=='unseen-long' else r['suite']!='10')


def compare(tables,left,right,scope,seeds):
    rows=[[r for r in tables[tag(left,s)].values() if section(r,scope)] for s in seeds]
    tasks=sorted({(r['suite'],r['task']) for rs in rows for r in rs})
    values=np.zeros((len(seeds),len(tasks),2),int);n=np.zeros_like(values[:,:,0])
    wins=losses=initial=0
    for i,rs in enumerate(rows):
        for r in rs:
            b=tables[tag(right,seeds[i])][r['id']];j=tasks.index((r['suite'],r['task']))
            values[i,j]+=[r['goal'],b['goal']];n[i,j]+=1
            wins+=r['goal']>b['goal'];losses+=r['goal']<b['goal'];initial+=r['initial']==b['initial']
    rng=np.random.default_rng(270101)
    si=rng.integers(len(seeds),size=(10000,len(seeds)));ti=rng.integers(len(tasks),size=(10000,len(tasks)))
    diff=values[:,:,0]-values[:,:,1]
    samples=diff[si[:,:,None],ti[:,None,:]].sum((1,2))/n[si[:,:,None],ti[:,None,:]].sum((1,2))
    return dict(n=int(n.sum()),seeds=len(seeds),instructions=len(tasks),goals=values.sum((0,1)).tolist(),wins=int(wins),losses=int(losses),
        exact_initial=int(initial),difference=float(diff.sum()/n.sum()),interval95=np.quantile(samples,[.025,.975]).tolist())


def source_evidence():
    modes={}
    for mode in ('signed','direct'):
        for seed in SEEDS:
            name=tag(mode,seed);d=R/'training'/name
            rounds=[read(d/f'r{j:02d}.json') for j in range(24)]
            maps=[r['result'] for r in rounds]
            assert all(a['result']['head_sha']==b['behavior'] for a,b in zip(rounds,rounds[1:]))
            rc=read(R/'models'/(name+'.json'));assert rc['source_opposite']==sum(r['opposite'] for r in maps)
            rec=[read(Q/'audit/source'/name/f'r{j:02d}.json') for j in range(24)]
            episodes=[k for r in rec for k in r['episodes'].values()]
            modes[name]=dict(goals=sum(r['goals'] for r in maps),episodes=len(episodes),opposite_pairs=sum(r['opposite'] for r in maps),
                paired=144,exact_initial=sum(p['same_initial'] for r in maps for p in r['pairs']),update_rounds=sum(r['step_scale']>0 for r in maps),
                seconds=sum(r['seconds'] for r in rounds),sampled_hazards=sum(r['true_candidates'] for r in maps),
                max_logit_replay=max(r['max_replayed_logit_error'] for r in maps),max_bernoulli_kl=max(r['bernoulli_kl'] for r in maps),
                source_goal_curve=[r['goals'] for r in maps],opposite_curve=[r['opposite'] for r in maps],
                motion_gradient=[r['gradient']['motion'] for r in maps],max_actual_update=max(r['difference_norm'] for r in maps),
                preflight=read(d/'preflight.json'),held_donor_source_slots=len(rc['donors']))
    return modes


def dose(table):
    rows=list(table.values());hist=collections.Counter(p for r in rows for p in r['second_phases'])
    return dict(episodes=len(rows),successes=sum(r['goal'] for r in rows),controls=sum(r['steps'] for r in rows),queries=sum(r['queries'] for r in rows),
        completed_blocks=sum(r['complete_blocks'] for r in rows),phase_histogram=dict(sorted(hist.items())),named_eligible=sum(r['named_eligible'] for r in rows),
        grasps=sum(r['grasp'] for r in rows),lifts=sum(r['lift25mm'] for r in rows),candidates=sum(r['sampled_candidates'] for r in rows),
        sampled_opens=sum(r['sampled_opens'] for r in rows))


def prefix_measure(tables,left,right):
    results={}
    for seed in SEEDS:
        a=tag(left,seed);b=tag(right,seed);rows=[]
        for cid,x in tables[a].items():
            y=tables[b][cid]
            with np.load(R/'held'/a/(cid+'.npz')) as l,np.load(R/'held'/b/(cid+'.npz')) as r:
                upto=min(x['steps'],y['steps']);left_open=set(x['open_ticks']);right_open=set(y['open_ticks'])
                fork=next((t for t in range(upto) if (t in left_open)!=(t in right_open)),None)
                end=upto if fork is None else fork
                lq=l['q'];rq=r['q'];la=l['a'];ra=r['a']
                shot_ticks=np.intersect1d(l['photo_ticks'],r['photo_ticks']);shot_ticks=shot_ticks[shot_ticks<=end]
                pics=np.array_equal(l['photos'][np.searchsorted(l['photo_ticks'],shot_ticks)],r['photos'][np.searchsorted(r['photo_ticks'],shot_ticks)])
                rows.append(dict(id=cid,first_different_launch=fork,initial_match=x['initial']==y['initial'],prior_actions_equal=np.array_equal(la[:end],ra[:end]),
                    measured_q_equal=np.array_equal(lq[:end+1],rq[:end+1]),scheduled_camera_samples_equal=pics,prior_controls=end,
                    arm_diff_at_first_cut=float(np.abs(la[fork,:6]-ra[fork,:6]).max()) if fork is not None else None,
                    jaw_diff_at_first_cut=bool(la[fork,6]!=ra[fork,6]) if fork is not None else None,
                    ee_mm_four_controls_later=float(1000*np.linalg.norm(lq[min(fork+4,upto),:3]-rq[min(fork+4,upto),:3])) if fork is not None else None))
        results[str(seed)]=rows
    return results


def figures(tables,source,comparisons,out):
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    names=('signed','direct','donor');labels=('Signed','Direct','Source donor')
    for off,scope,color in [(0,'all','#146d68'),(.20,'withheld-short','#b35e2c'),(.40,'unseen-long','#5b658e')]:
        vals=[100*comparisons[f'{x}-fixed10'][scope]['difference'] for x in names]
        cis=np.array([comparisons[f'{x}-fixed10'][scope]['interval95'] for x in names]).T*100
        y=np.arange(len(names))+off
        axes[0].errorbar(vals,y,xerr=np.maximum(0,np.vstack([vals-cis[0],cis[1]-vals])),fmt='o',capsize=3,label=scope,color=color)
    axes[0].axvline(0,c='#666',lw=1);axes[0].set_yticks(np.arange(3)+.2,labels=labels);axes[0].set_xlabel('Goal difference from fixed10 (percentage points)');axes[0].legend(fontsize=8)
    for mode,color in zip(names,('#146d68','#b35e2c','#5b658e')):
        counts=collections.Counter(i for s in SEEDS for r in tables[tag(mode,s)].values() for i in r['second_phases'])
        axes[1].plot(range(5,16),[100*counts[i]/sum(counts.values()) for i in range(5,16)],'-o',ms=3,label=mode,color=color)
    axes[1].set(xlabel='Actual second query phase',ylabel='Percent of observed second queries');axes[1].legend()
    fig.savefig(out/'outcomes_and_timing.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(8,5.2),sharex=True,constrained_layout=True)
    for mode,color in [('signed','#146d68'),('direct','#b35e2c')]:
        for i,s in enumerate(SEEDS):
            a=source[tag(mode,s)];x=np.arange(1,25)
            ax[0].plot(x,np.cumsum(a['opposite_curve']),color=color,alpha=.65,label=mode if i==0 else None)
            ax[1].plot(x,a['motion_gradient'],color=color,alpha=.65)
    ax[0].set_ylabel('Cumulative opposite-return pairs');ax[0].legend();ax[1].set(xlabel='Source optimizer update',ylabel='Gradient norm into timing mixer');fig.savefig(out/'training_support.png',dpi=160);plt.close(fig)


def footage(tables,out):
    result={}
    for method,table in tables.items():
        for cid,row in table.items():
            with np.load(R/'held'/method/(cid+'.npz')) as z:
                raw=z['photos'];n,h,w=raw.shape[0],raw.shape[2],raw.shape[3]
                img=Image.new('RGB',(8*2*w,((n+7)//8)*h))
                for j,p in enumerate(raw):img.paste(Image.fromarray(np.concatenate(p,axis=1)),((j%8)*2*w,j//8*h))
                dest=out/'shots'/method/(cid+'.webp');dest.parent.mkdir(parents=True,exist_ok=True);img.save(dest,format='WEBP',quality=78,method=1)
                result.setdefault(cid,{})[method]=dict(t=z['photo_ticks'].tolist(),goal=row['goal'],calls=row['open_ticks'],n=row['steps'],name=str(z['instruction']),image=str(dest.relative_to(out)))
    return result


def render(results,out):
    cmp=results['comparisons'];dose_rows=results['held_dose'];src=results['source'];rows=[]
    for a,b in [('signed','direct'),('signed','donor'),('signed','fixed10'),('direct','fixed10')]:
        for scope in ('all','withheld-short','unseen-long'):
            x=cmp[f'{a}-{b}'][scope];ci=x['interval95'];v=[f'{a} vs {b}',scope,f"{x['goals'][0]} / {x['n']}",f"{x['goals'][1]} / {x['n']}",f"{100*x['difference']:.1f} [{100*ci[0]:.1f}, {100*ci[1]:.1f}]",f"{x['wins']} / {x['losses']}"];rows.append('<tr>'+''.join('<td>'+html.escape(str(k))+'</td>' for k in v)+'</tr>')
    tab=[]
    for k,s in src.items():tab.append(f"<tr><td>{k}</td><td>{s['goals']} / 288</td><td>{s['opposite_pairs']} / 144</td><td>{s['update_rounds']} / 24</td><td>{s['sampled_hazards']}</td><td>{max(s['motion_gradient']):.4f}</td></tr>")
    costs=[]
    for k,r in dose_rows.items():costs.append(f"<tr><td>{k}</td><td>{r['successes']} / 44</td><td>{r['queries']}</td><td>{r['controls']}</td><td>{r['completed_blocks']}</td><td>{r['lifts']} / {r['named_eligible']}</td></tr>")
    r=footage(results['tables'],out)
    page="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Learning when to refresh a frozen command queue</title><style>body{max-width:940px;margin:2rem auto;padding:0 1rem;font:16px system-ui;color:#19312a;background:#fcfbf7}h1,h2{line-height:1.16}p{max-width:80ch}img{width:100%;height:auto}table{width:100%;border-collapse:collapse;display:block;overflow:auto}th,td{padding:.4rem .65rem;border-bottom:1px solid #becbc4;text-align:left;white-space:nowrap}a{color:#12655d}label{display:inline-block;margin:.5rem}canvas{width:336px;image-rendering:pixelated;max-width:90%}select{font:inherit}input{width:260px}</style><h1>Learning when to refresh a frozen command queue</h1><p>A single frozen command motor issued every action. Separate signed and direct clocks learned when to issue its next plan from official terminal success on nominal source episodes. Both paid for two plans in every complete 20-control block. Held data use previously reserved placements 29 and 42. Twelve short instructions were withheld from clock training. The motor also had no action demonstrations for the ten long instructions.</p><h2>Held physical outcomes</h2><img src="outcomes_and_timing.png" alt="Paired physical goal effects and realized query distributions"><p>Differences and 95% intervals are in percentage points. Resampling uses whole instructions and clock-training seeds. Each fit measured 44 starts. Fixed10 ran once on the 44 physical states and supplies the common comparison for the three fitted seeds.</p><table><tr><th>Comparison</th><th>Scope</th><th>First goals</th><th>Second goals</th><th>Difference [95%]</th><th>Wins / losses</th></tr>__ROWS__</table><h2>Actual query use and target acquisition</h2><table><tr><th>Clock</th><th>Goals</th><th>Queries</th><th>Controls</th><th>Full blocks</th><th>Named held lifts ≥25 mm</th></tr>__COSTS__</table><h2>Source reward support</h2><img src="training_support.png" alt="Physical source reward support and gradient into the timing mixer"><table><tr><th>Fit</th><th>Goals</th><th>Opposite sibling returns</th><th>Nonzero steps</th><th>Stochastic choices</th><th>Max. mixer gradient norm</th></tr>__SOURCE__</table><p>The frozen observer, token issuer and forecast tensors were checked throughout training. An early diagnostic detected a frozen-gradient flag on the private timing mixer. All six formal fits restarted before any held reset. The source rows shown here come from those complete formal fits.</p><h2>Recorded exterior and wrist cameras</h2><label>Case <select id="case"></select></label><label>Clock <select id="arm"></select></label><h3 id="name"></h3><canvas id="v" width="112" height="56"></canvas><p id="status"></p><button id="play">Play</button><input type="range" id="t" min="0" value="0"><p>Each frame shows the latest saved physical observation at or before the control shown. The official success flag, real query count and 20 Hz clock come from the same trajectory.</p><p><a href="../results.json">Numerical results</a> · <a href="../protocol.json">Enrollment</a> · <a href="../audit/trajectory_hashes.json">Per-trajectory digests</a></p><script>const D=__FOOTAGE__,E=x=>document.getElementById(x);let image=new Image(),active,interval;for(let x of Object.keys(D).sort())E('case').add(new Option(x,x));for(let x of Object.keys(Object.values(D)[0]).sort())E('arm').add(new Option(x,x));function update(){clearInterval(interval);interval=null;E('play').textContent='Play';active=D[E('case').value][E('arm').value];E('name').textContent=active.name;E('t').max=active.n;E('t').value=0;image=new Image();image.onload=draw;image.src=active.image}function draw(){if(!image.naturalWidth)return;let t=+E('t').value,i=0;while(i+1<active.t.length&&active.t[i+1]<=t)i++;E('v').getContext('2d').drawImage(image,(i%8)*112,Math.floor(i/8)*56,112,56,0,0,112,56);let last=active.calls.filter(x=>x<=t).at(-1);E('status').textContent='Control '+t+' · image '+active.t[i]+' · last query '+last+' · total '+active.calls.length+' queries · final goal '+(active.goal?'reached':'missed')}E('case').onchange=E('arm').onchange=update;E('t').oninput=draw;E('play').onclick=()=>{if(interval){clearInterval(interval);interval=null;E('play').textContent='Play';return}E('play').textContent='Pause';interval=setInterval(()=>{if(+E('t').value>=active.n){clearInterval(interval);interval=null;E('play').textContent='Play';return}E('t').value=+E('t').value+2;draw()},100)};update()</script>"""
    page=page.replace('__ROWS__',''.join(rows)).replace('__SOURCE__',''.join(tab)).replace('__COSTS__',''.join(costs)).replace('__FOOTAGE__',json.dumps(r,separators=(',',':')).replace('</','<\\/'))
    (out/'index.html').write_text(page)


def main():
    while not (Q/'audit/verified.json').is_file() or not (R/'exact_replay_complete.json').is_file():time.sleep(12)
    tables={p.stem:read(p) for p in (Q/'audit/held').glob('*.json')}
    assert len(tables)==10
    source=source_evidence();pairs=[('signed','direct'),('signed','donor'),('signed','fixed10'),('direct','fixed10'),('donor','fixed10')]
    comparisons={f'{a}-{b}':{scope:compare(tables,a,b,scope,SEEDS) for scope in ('all','withheld-short','unseen-long')} for a,b in pairs}
    per_seed={str(s):{f'{a}-{b}':compare(tables,a,b,'all',(s,)) for a,b in pairs} for s in SEEDS}
    prefixes={f'{a}-{b}':prefix_measure(tables,a,b) for a,b in (('signed','direct'),('signed','donor'))};save(Q/'prefixes.json',prefixes)
    all_episodes=[r for table in tables.values() for r in table.values()]
    for f in (Q/'audit/source').glob('*/*.json'):all_episodes+=list(read(f)['episodes'].values())
    replay=dict(episodes=len(all_episodes),controls=sum(r['steps'] for r in all_episodes),max_issued_token_error=max(r['issued_token_replay_error'] for r in all_episodes),
        max_arm_command_error=max(r['forecast_arm_replay_error'] for r in all_episodes),jaw_differences=sum(r['forecast_jaw_replay_disagreements'] for r in all_episodes),
        max_held_logit_replay_error=max(r['held_logit_replay_error'] for r in all_episodes))
    assert replay['episodes']==2168
    results=dict(comparisons=comparisons,per_seed=per_seed,source=source,held_dose={k:dose(v) for k,v in tables.items()},motor_replay=replay,
        exact_same_calendar_gpu_replay=read(R/'exact_replay_complete.json'),physical_cameras='Exterior and wrist RGB sampled every 12 native controls and at termination for each held trial. Full applied commands, state, issued tokens and plans retained on each native tick or launch.',
        source_scope='Identities outside the 18 return-fitting tasks; standard 30 familiar warm-motor tasks includes 12 of these 22 target instructions, and 10 long instructions are new to action training.')
    save(Q/'results.json',results)
    out=Q/'reader';out.mkdir(exist_ok=True);figures(tables,source,comparisons,out);render(dict(**results,tables=tables),out)
    files=read(Q/'audit/trajectory_hashes.json')
    for rel,signature in files.items():assert sha(R/rel)==signature
    archive=Q/'portable';archive.mkdir(exist_ok=True)
    for f in Path(__file__).parent.glob('queue_clock*'):
        if f.is_file() and f.suffix in ('.py','.sh','.md'):shutil.copyfile(f,archive/f.name)
    dependencies={str(p.relative_to(Q)):sha(p) for pattern in ('portable/*','qualified/code/*.py','qualified/held_code/*.py','qualified/exact_replay/*.json','qualified/models/*','qualified/training/*/preflight.json','qualified/training/*/calibration.json','qualified/training/*/r??.json','qualified/held/*/verified.json','reader/shots/*/*.webp') for p in Q.glob(pattern) if p.is_file()}
    save(Q/'files.json',dependencies)
    receipt=dict(source=1728,held=440,verified_physical_trajectories=2168,formal_source_updates=144,clock_fits=6,
        worker=read(H/'worker/receipt.json')['id'],motor_sha256=read(Q/'protocol.json')['motor_sha256'],
        excluded_diagnostic_paths=len(list((Q/'source').glob('*/*/*.npz'))),same_schedule_parity=True,
        archive_sha256={str(p.relative_to(Q)):sha(p) for p in (Q/'implementation_amendment.json',Q/'protocol.json',Q/'results.json',Q/'prefixes.json',Q/'files.json',
            Q/'audit/verified.json',Q/'audit/trajectory_hashes.json',R/'held/decision_lock.json',R/'finished.json',R/'exact_replay_complete.json',out/'index.html',out/'training_support.png',out/'outcomes_and_timing.png')},
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save(Q/'verified.json',receipt)


if __name__=='__main__':main()
