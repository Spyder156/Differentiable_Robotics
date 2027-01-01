"""Publish the sealed allocation experiment with measured LIBERO views and schedules."""
import json,sys
from datetime import datetime,timezone
from html import escape
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from allocation60_score import read,sha,store

COLORS=('#37564d','#bf521e','#447393','#74578a')

def example(root,case):
    tags=['fixed10','signed_11','direct_11','donor_11']
    fig,axes=plt.subplots(4,2,figsize=(10,6.2),layout='constrained',gridspec_kw={'width_ratios':[1,3]})
    for i,tag in enumerate(tags):
        with np.load(root/'held'/tag/(case['id']+'.npz')) as z:
            shots=z['photos'];ft=z['photo_ticks'];a=z['a'];calls=z['launch'];goal=bool(z['goal']);idx=int(np.abs(ft-60).argmin())
            ax=axes[i,0];ax.imshow(np.concatenate(shots[idx],axis=1));ax.set_axis_off();ax.set_title(f'{tag} · tick {ft[idx]}',fontsize=9)
            ax=axes[i,1];span=min(120,len(a))
            ax.plot(np.arange(span),a[:span,6],color='#526a65',lw=1,label='gripper command')
            for t in range(0,span,20):ax.axvline(t,color='#d4d9d4',lw=1.5 if t%60==0 else .7,linestyle='--')
            use=calls[calls<span];ax.vlines(use,-.35,.35,color=COLORS[i],lw=2.5,label='paid renewal')
            ax.set(xlim=(0,120),ylim=(-1.35,1.35),yticks=[-1,1],title=f'{"Goal met" if goal else "Goal missed"} · {len(calls)} paid calls over {len(a)} controls')
            ax.title.set_fontsize(9);ax.spines[['right','top']].set_visible(False)
            if i==3:ax.set_xlabel('Physical control tick · dashed lines every 20 controls')
    fig.suptitle(f'Matched physical start · {case["id"]}',fontsize=14)
    out=f'example_{case["id"]}.png';fig.savefig(root/out,dpi=140);plt.close(fig);return out

def render(out):
    num=read(out/'numeric_verified.json');s=read(out/'scores.json');reg=read(out/'protocol.json')
    held=s['held'];comp=s['comparisons']
    cases=read(out/'cases.json')
    examples=[next(c for c in reg['held'] if (c['suite']=='10')==long and all(cases[t][c['id']]['ticks']>=60 for t in ('fixed10','signed_11','direct_11','donor_11'))) for long in (False,True)]
    figs=[example(out,c) for c in examples]
    fig,axes=plt.subplots(2,1,figsize=(12,5.9),layout='constrained')
    for ax,c in zip(axes,examples):
        cid=c['id'];chart=[('Fixed 10',cases['fixed10'][cid]['full_blocks'][0]),('Initial shared law',[x for x in cases['signed_11'][cid]['initialized_same_draw_openings'] if x<60]),('Signed, seed 11',cases['signed_11'][cid]['full_blocks'][0]),('Direct, seed 11',cases['direct_11'][cid]['full_blocks'][0]),('Source calendar',cases['donor_11'][cid]['full_blocks'][0])]
        for x,y,shade in [(0,20,'#eef0e7'),(20,40,'#faf4e9'),(40,60,'#eef0e7')]:ax.axvspan(x-.5,y-.5,color=shade)
        for j,(label,ph) in enumerate(chart):
            y=4-j
            ax.hlines(y,0,59,color='#b3bdb4',lw=.9)
            ax.scatter(ph,[y]*len(ph),color=['#37564d','#8a8d84','#bf521e','#447393','#74578a'][j],marker='|',linewidth=2.4,s=100,zorder=2)
            # Alternate label height for consecutive calls to preserve readability.
            for k,t in enumerate(ph):ax.annotate(str(t),(t,y),xytext=(0,-11 if k%2 else 5),textcoords='offset points',ha='center',fontsize=7)
        ax.set(xlim=(-1,60),ylim=(-.6,4.6),xticks=range(0,61,10),yticks=range(5),yticklabels=[x[0] for x in chart][::-1])
        ax.set_title(f'{cid} · first complete sixty-control block',loc='left')
        ax.spines[['top','right','left']].set_visible(False)
    axes[-1].set_xlabel('Physical control tick · numbers mark all six paid openings')
    fig.savefig(out/'six_openings.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for tag,col in zip(['fixed10','signed_11','direct_11','donor_11'],COLORS):
        a=held[tag];x=np.arange(1,21);y=np.array([a['gap_counts'].get(str(i),0) for i in x]);axes[0].plot(x,y/y.sum(),'.-',label=tag,color=col)
        x=np.arange(0,7);y=np.array([a['occupancy_counts'].get(str(i),0) for i in x]);axes[1].plot(x,y/y.sum(),'.-',color=col)
    for ax,lbl in zip(axes,('Gap between paid openings (controls)','Openings in a 20-control subdivision')):
        ax.set_xlabel(lbl);ax.set_ylabel('Fraction of observations');ax.spines[['right','top']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('How the source-trained clock allocated its six renewals · seed 11')
    fig.savefig(out/'schedules.png',dpi=155);plt.close(fig)
    neutral=s['exact_neutral']
    fig,axes=plt.subplots(2,1,figsize=(10,5.4),layout='constrained',sharex=True)
    for ax,tag,col in zip(axes,['signed_11','direct_11'],COLORS[1:3]):
        measured=held[tag]['initialized_same_draw']
        t=np.arange(1,60);ax.plot(t,measured['deployed_phase_open_probability'][1:],color=col,lw=1.6,label='Trained, actual native episodes')
        ax.plot(t,measured['initial_phase_open_probability'][1:],color='#727469',lw=1,label='Initial law, identical uniform draws and horizon')
        ax.plot(t,neutral['expected_phase_open_probability'][1:],'--',color='#222',lw=1,label='Analytic initial expectation')
        ax.set_ylabel('Opening probability');ax.set_title(tag,loc='left');ax.axvline(20,color='#ddd');ax.axvline(40,color='#ddd');ax.spines[['right','top']].set_visible(False)
    axes[0].legend(fontsize=8,frameon=False,ncol=2);axes[1].set_xlabel('Block phase · compulsory opening at phase zero omitted')
    fig.savefig(out/'initial_and_learned.png',dpi=150);plt.close(fig)
    ir=''.join(f'<tr><th>{tag}</th><td>{100*held[tag]["initialized_same_draw"]["fraction_blocks_reallocated"]:.1f}%</td><td>{100*held[tag]["fraction_60_blocks_reallocated"]:.1f}%</td><td>{100*held[tag]["initialized_same_draw"]["fraction_schedules_changed"]:.1f}%</td></tr>' for tag in ('signed_11','signed_22','direct_11','direct_22'))
    pooled=comp['signed_minus_direct_all']
    ci=pooled['task_seed_ci95']
    conclusion=(f'The signed clock solved {pooled["goals"][0]}/{pooled["pairs"]} held deployments, compared with {pooled["goals"][1]}/{pooled["pairs"]} for the direct gate. '
                f'The same frozen motor on a ten-control calendar solved {held["fixed10"]["goals"]}/44 unique starts. Signed minus direct was {100*pooled["delta"]:+.1f} percentage points; '
                f'the 95% interval across paired instructions and seeds was [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]. '
                'Timings changed substantially under native reward training. This sample did not establish a gain in task completion.')
    hr=''.join(f'<tr><th>{escape(k)}</th><td>{v["goals"]}/44</td><td>{v["goals_per_suite"]["10"]}/20</td><td>{v["complete60"]:,}</td><td>{100*v["fraction_60_blocks_reallocated"]:.1f}%</td><td>{v["calls_per_100"]:.2f}</td></tr>' for k,v in held.items())
    values=[]
    for name in ('signed_minus_direct','signed_minus_fixed10','signed_minus_donor'):
        a=comp[name+'_all'];v=a['task_seed_ci95']
        values.append(f'<tr><th>{escape(name.replace("_"," "))}</th><td>{a["paired_wins"]}/{a["paired_losses"]}</td><td>{100*a["delta"]:+.1f} pp</td><td>[{100*v[0]:+.1f}, {100*v[1]:+.1f}]</td></tr>')
    train=''.join(f'<tr><th>{name}</th><td>{v["discordant_pairs"]}/96</td><td>{v["mixer_changed"]}/16</td><td>{v["first_nonzero_mixer_update"]}</td></tr>' for name,v in s['source'].items())
    pics=''.join(f'<img src="{name}" alt="Real native exterior and wrist images alongside actual motor commands and renewal times">' for name in figs)
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Six renewals over sixty controls</title><style>
body{{font:16px/1.52 system-ui;color:#172f2b;background:#f8f7f2;margin:0}}main{{max-width:970px;margin:auto;padding:3rem 1.1rem}}h1{{font-size:clamp(1.9rem,5vw,3.6rem);line-height:1.08}}h2{{margin-top:2.2rem}}img{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #bdccc1;text-align:left;padding:.5rem}}a{{color:#165f50}}</style><main><h1>Can a robot save renewals during a carry and spend them during manipulation?</h1>
<p>The frozen two-camera command motor received six openings per complete sixty controls. The first opening was compulsory. Intervals could range from one to twenty controls. Within a sixty-control block the clock could concentrate several openings into one twenty-control interval. All actual commands came directly from the active twenty-command forecast.</p>
<p>Two clocks saw the same causal history, held plan token and remaining budget. The signed clock compared a full 96-dimensional change of direction with a learned contextual direction. The direct clock used the current 96-dimensional state. The sole training signal was the official terminal task outcome. At initialization both clocks assigned equal probability to every feasible calendar. Each trained from 192 actual episodes on eighteen source instructions; two independent fits per clock were frozen before held trials.</p>
<h2>Held whole-task outcomes</h2><p><strong>{conclusion}</strong></p><p>There were 44 matched starts across 22 instructions. Twelve short tasks were novel to reward fitting and familiar to the action motor. Ten long tasks were also excluded from motor fitting. The fixed reference was physically executed once per start. Each learned or replayed clock ran once per seed per start. Partial final blocks contribute to the reported total query rate.</p>
<table><tr><th>Deployed clock</th><th>All goals</th><th>Long goals</th><th>Full blocks</th><th>Full blocks shifting calls across 20</th><th>Calls/100</th></tr>{hr}</table><p>Donor replays an entire calendar drawn from the signed model’s own last four source updates. It receives no current episode observations when selecting those launch times.</p><table><tr><th>Paired contrast</th><th>Gains/losses</th><th>Goal difference</th><th>95% task/seed interval (pp)</th></tr>{''.join(values)}</table><img src="schedules.png" alt="Physical inter-opening gap and local query occupancy distributions">
<h2>Which timings changed during learning?</h2><p>A uniformly sampled legal calendar already reallocates openings across the twenty-control subdivisions in {100*neutral["fraction_blocks_reallocated"]:.1f}% of complete blocks. For each learned held episode, we replayed that initial law with identical per-tick random draws for exactly the observed episode duration. This comparison measures timing only. A native initial-law goal was not measured.</p><table><tr><th>Clock</th><th>Initial draws shifting across 20</th><th>Trained blocks shifting across 20</th><th>Complete schedules changed</th></tr>{ir}</table><img src="initial_and_learned.png" alt="Initial versus deployed probabilities across the 60-control block"><h2>Native return credit</h2><table><tr><th>Fit</th><th>Source pairs with different goals</th><th>Updates changing the mixer</th><th>First nonzero update</th></tr>{train}</table><p>Only decisions for which both opening and waiting were legal entered the gradient. Both sibling trajectories shared a physical reset and used independent clock draws. The frozen motor’s commands matched independent same-schedule playback.</p>
<h2>Six opening ticks on an actual block</h2><img src="six_openings.png" alt="Exact opening times for fixed, initial, signed, direct and source schedules on the two prespecified physical examples"><h2>Two registered starting states</h2><p>Each panel uses the first enrolled short or long scene where all four deployed comparison arms reach tick 60. The shaded spans identify the three twenty-control subdivisions. Both camera images come from the shown rollout. The gray trace is the gripper command; colored ticks mark paid renewals. The different clocks evolve under their own controls. All scores include every registered trial.</p>{pics}
<p>Native layouts 14 and 39 were held out from the new return fits. Layout 39 also appeared in an earlier separate camera-only diagnostic. No data or outcomes from that diagnostic entered these clocks.</p>
<p><a href="scores.json">Paired estimates and timing statistics</a> · <a href="cases.json">Actual per-episode schedules</a> · <a href="protocol.json">Preregistered roster</a> · <a href="numeric_verified.json">Independent verification</a></p></main></html>"""
    (out/'index.html').write_text(html)
    store(out/'verified.json',dict(**num,utc=datetime.now(timezone.utc).isoformat(),reader=sha(out/'index.html'),
            figures={p:sha(out/p) for p in ['schedules.png','six_openings.png','initial_and_learned.png',*figs]},native_source_and_held_complete=True))
if __name__=='__main__':render(Path(sys.argv[1]))
