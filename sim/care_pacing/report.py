"""Generate an offline report from audited native trials and actual synchronized camera tapes."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from register import ROOT,sha,seal
from audit import comparison

MAIN=('fixed-normal','fixed-weighted11','geom-normal','geom-weighted11')
NAMES=('Fixed 10','Learned pace','Turn clock','Turn + pace')


def make_factors(rows):
    bank={}
    for r in rows:bank.setdefault(r['arm'],{})[r['id']]=r
    ids=sorted(set.intersection(*[set(bank[k]) for k in MAIN]))
    diff={}
    for m in ('uniform','weighted'):
        for seed in (11,22,33):
            pp='fixed-'+m+str(seed);both='geom-'+m+str(seed)
            vals=[(bank[both][i]['success']-bank['geom-normal'][i]['success'])-
                  (bank[pp][i]['success']-bank['fixed-normal'][i]['success'])for i in ids]
            groups=np.asarray([bank[both][i]['suite']+str(bank[both][i]['task'])for i in ids])
            means=np.array([np.mean(np.asarray(vals)[groups==k])for k in sorted(set(groups))])
            rng=np.random.default_rng(2213);bs=rng.choice(means,(12000,len(means))).mean(1)
            diff[m+str(seed)]=dict(points=float(means.mean()),ci=np.quantile(bs,[.025,.975]).tolist(),
                                    counts=[int(np.sum([bank[k][i]['success']for i in ids]))for k in ('fixed-normal',pp,'geom-normal',both)])
    sampling={}
    for c in ('fixed','geom'):
        # Three seeds share the same physical starts. Resample whole tasks across all fits.
        a=[bank[c+'-weighted'+str(s)][i] for i in ids for s in (11,22,33)]
        b=[bank[c+'-uniform'+str(s)][i] for i in ids for s in (11,22,33)]
        sampling[c]=comparison(a,b)
    exposure={}
    for arm in MAIN:
        rr=[bank[arm][i]for i in ids]
        exposure[arm]=dict(early_pulses=sum(r['early_non_normal']for r in rr),
            partial_history_pulses=sum(r['padded_history_non_normal']for r in rr),
            early_offers=sum(r['early_offers']for r in rr),lightweight_temporal_evaluations=sum(r['temporal_aux_evaluations']for r in rr),
            arm_jaw_transitions=sum(r['actual_applied_jaw_transitions']for r in rr),
            by_layout={k:dict(success=sum(r['success']for r in rr if r['layout']==k),
                              n=sum(r['layout']==k for r in rr)) for k in (38,46)})
    return bank,ids,dict(count=len(ids),factorial=diff,sampling=sampling,exposure=exposure)


def chosen(bank,ids):
    def flag(i,a,b,k):
        x,y=bank[a][i][k],bank[b][i][k]
        return False if x is None or y is None else x>y
    selected=[]
    for a,b,key,reason in [('fixed-weighted11','fixed-normal','success','Learned pace gained the goal'),
            ('fixed-normal','fixed-weighted11','success','Learned pace lost the goal'),
            ('geom-weighted11','geom-normal','success','Learned pace gained the goal under the turn clock'),
            ('geom-normal','geom-weighted11','success','Learned pace lost the goal under the turn clock'),
            ('fixed-weighted11','fixed-normal','lift','Learned pace lifted the target')]:
        matches=[i for i in ids if i not in [q[0]for q in selected]and flag(i,a,b,key)]
        if matches:selected.append((matches[0],reason))
    return selected or [(ids[0],'First registered paired start')]


def locate(r):
    tag=r['arm'];g='reference'if tag in ('fixed-normal','geom-normal')else 'learned'
    return ROOT/g/'branches'/(r['id']+'_'+tag+'.npz')


def film(r,output):
    f=locate(r)
    with np.load(f)as z:
        rgb=z['front_film'];wrist=z['wrist_film'];frames=z['frames'];n=int(z['steps']);launch=set(z['launch'].tolist())
        choice=z['choice'];phase=z['phase'];rate=z['advance'];grasp=z['grasp'][:,z['targets']];rise=z['rise'][:,z['targets']]
        caption='goal reached'if z['goal']else'time limit'
    output.parent.mkdir(exist_ok=True,parents=True)
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','384x264','-r','5/2','-i','-',
         '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE)as movie:
        for i,t in enumerate(frames):
            image=Image.new('RGB',(384,264),'#18232a')
            for col,x in enumerate((rgb[i],wrist[i])):
                image.paste(Image.fromarray(x).resize((192,192),Image.Resampling.NEAREST),(col*192,17))
            dr=ImageDraw.Draw(image);dr.text((4,1),'EXTERIOR',fill='white');dr.text((196,1),'WRIST',fill='white')
            j=min(int(t),n-1);dr.text((5,212),f'Control {t}/{n}   Held-plan phase {phase[j]:.1f}   Rate {rate[j]:g}',fill='white')
            paid=[v for v in launch if max(0,t-7)<=v<=t]
            selected=[f'{k}:{("normal","half","hold")[choice[k]]}' for k in range(max(0,int(t)-7),min(n,int(t)+1))if choice[k]>=0]
            dr.text((5,228),f'New plans {paid or "-"}     Rate choices {", ".join(selected) or "-"}',fill='#c4dddf')
            measured=bool((grasp[t]&(rise[t]>.025)).any())
            dr.text((5,244),caption if t==n else 'Target grasp and lift >25 mm'if measured else ' ',fill='#f3c64f')
            movie.stdin.write(np.asarray(image).tobytes())
        movie.stdin.close()
        if movie.wait():raise RuntimeError('ffmpeg failed')


def chart(bank,ids,where):
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    color=['#334b5e','#32846c','#986229','#755998']
    for j,slice_ in enumerate(('familiar','long')):
        use=[i for i in ids if (bank['fixed-normal'][i]['suite']=='10')==(slice_=='long')]
        y=[sum(bank[a][i]['success']for i in use)for a in MAIN]
        axes[j].bar(range(4),y,color=color,width=.72);axes[j].set_ylim(0,len(use)*1.09)
        axes[j].set_ylabel('Official tasks solved');axes[j].set_title(f'{slice_.capitalize()} instructions · {len(use)} starts')
        axes[j].set_xticks(range(4),['Fixed 10','Pace','Turn','Turn + pace']);axes[j].spines[['top','right']].set_visible(False)
        for x,v in enumerate(y):axes[j].text(x,v+.02*len(use),str(v),ha='center')
    fig.savefig(where,dpi=155);plt.close(fig)


def phase_chart(bank,case,out):
    fig,axes=plt.subplots(4,1,figsize=(10,5.6),sharex=True,layout='constrained')
    for ax,arm,label in zip(axes,MAIN,NAMES):
        with np.load(locate(bank[arm][case])) as z:
            phase=z['phase'];tick=np.arange(len(phase));rate=z['advance'];calls=z['launch']
            ax.plot(tick/20,phase,color='#657782',lw=.85)
            ax.scatter(calls/20,np.zeros(len(calls)),s=4,color='#21485b')
            for value,color in ((.5,'#258268'),(0,'#c58826')):
                selected=rate==value
                ax.scatter(tick[selected]/20,phase[selected],s=7,color=color)
            ax.set_ylim(-1,16);ax.set_yticks([0,10]);ax.set_ylabel(label,rotation=0,ha='right',va='center',fontsize=9)
            ax.spines[['right','top']].set_visible(False)
    axes[0].set_title('Actual plan phase per physical tick · green half advance · ochre hold')
    axes[-1].set_xlabel('Simulator time (seconds) · dots at zero mark paid plan queries')
    fig.savefig(out,dpi=145);plt.close(fig)


def main():
    doc=json.loads((ROOT/'primary_native.json').read_text());bank,ids,stat=make_factors(doc['rows'])
    seal(ROOT/'factorial.json',stat);p=ROOT/'reader';p.mkdir(exist_ok=True);chart(bank,ids,p/'task_outcomes.png')
    clips=[]
    for i,why in chosen(bank,ids):
        videos=[]
        for a,name in zip(MAIN,NAMES):
            f=p/'recordings'/f'{i}_{a}.mp4';film(bank[a][i],f)
            videos.append(f'<article><strong>{name}</strong><video playsinline controls preload="metadata" src="recordings/{f.name}"></video></article>')
        waveform=p/'recordings'/f'{i}_phase.png';phase_chart(bank,i,waveform)
        clips.append(f'<section><h3>{i} · {why}</h3><div class="movies">'+''.join(videos)+f'</div><img src="recordings/{waveform.name}" alt="Measured trajectory of plan phase across all four policies"></section>')
    rows=[]
    for arm,title in zip(MAIN,NAMES):
        z=[bank[arm][i]for i in ids];goals=sum(v['success']for v in z);calls=sum(v['calls']for v in z);ticks=sum(v['steps']for v in z)
        rows.append(f"<tr><th>{title}</th><td>{goals}/{len(z)}</td><td>{sum(v['lift']or 0 for v in z)}/{sum(v['targets']>0 for v in z)}</td><td>{sum(v['slow']for v in z)}</td><td>{sum(v['hold']for v in z)}</td><td>{calls}</td><td>{100*calls/ticks:.2f}</td></tr>")
    changes=[]
    for a,baseline,title in [(MAIN[1],MAIN[0],'Pacing at fixed ten'),(MAIN[3],MAIN[2],'Pacing under the turn clock')]:
        r=doc['comparisons'][a+'__'+baseline+'__all'];lo,hi=r['ci']
        changes.append(f'<li>{title} gained {r["gains"]} starts and lost {r["losses"]}. Paired difference {100*r["paired_task_mean"]:+.1f} pp (task-bootstrap 95% interval {100*lo:+.1f} to {100*hi:+.1f}).</li>')
    head='<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Within-plan pacing in LIBERO</title><style>body{max-width:1080px;margin:36px auto;padding:0 20px;font:16px/1.6 system-ui;color:#172c37;background:#fff}h1{font-size:2.3rem;line-height:1.1}h2{margin:2.4rem 0 .3rem}h3{font-size:1rem}table{border-collapse:collapse;width:100%}th,td{text-align:right;padding:8px 4px;border-bottom:1px solid #cdd9d8}th:first-child{text-align:left}.movies{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:9px}video,img{max-width:100%;display:block}a{color:#166550}</style><main>'
    body='<h1>When should a robot slow down within its current plan?</h1><p>The motor sees synchronized exterior and wrist images, measured gripper and arm state, the previous applied command and the instruction. At an eligible moment it can execute its plan normally, integrate half a command per tick, or hold its pose and previous jaw setting for four ticks. The native physics still advances on every tick.</p><img src="task_outcomes.png" alt="Task completions by controller and instruction family"><h2>Paired physical outcomes</h2><table><tr><th>Policy</th><th>Goal</th><th>Target lift</th><th>Half pulses</th><th>Holds</th><th>Plans</th><th>Plans / 100 ticks</th></tr>'+''.join(rows)+'</table><ul>'+''.join(changes)+'</ul><p>Every complete 20-tick interval buys precisely two 20-command proposals. The timing arm can place the second query at ticks 5 through 15. Official success ends an episode early, so total simulator time and total calls can differ. A new query can preempt the previous plan’s age-three/four/five pace opportunity. The raw audit counts every such case. Lift requires concurrent target grasp and measured height gain above 25 mm. Only starts with a named free target enter that denominator.</p><h2>Camera and command replays</h2><p>Examples use the first case identifier for each observed disagreement type. Both cameras are sampled once every eight simulator ticks and the last state is included. Every pace and plan indication comes from the applied control trace.</p>'+''.join(clips)+'<h2>Source and evaluation</h2><p>The frozen motor trained on familiar LIBERO demonstrations. The pace head trained on terminal differences between real normal, half and hold branches of identical observed histories. For each seed the uniform and consequence-weighted policies deploy the same source-selected optimization step. The frozen reference and constant-control trajectories had already been recorded before this shared-depth rule; no learned target policy had been fit or deployed, and the fitter reads source outcomes only. Source tasks and layouts for fitting and validation were fixed before deployment. The source forks begin after a hashed lead-in of at least twenty ticks. Live pacing starts at the first eligible offer, which can use left-padded history on tick three. The factorial table records how many pulses occurred before the source lead-in and how many auxiliary temporal evaluations each treatment performed. The independent live panel contains all forty instructions at layouts 38 and 46. This measures simulated manipulation with one frozen motor.</p><p><a href="../primary_native.json">Per-trial measurements and paired task intervals</a> · <a href="../factorial.json">Factorial and sampler estimates</a> · <a href="../protocol.json">Protocol</a> · <a href="../fit.json">All source fit results</a> · <a href="../sentinel/parity.json">Exact unmodified motor verification</a></p></main></html>'
    (p/'index.html').write_text(head+body)
    seal(ROOT/'reader_verified.json',dict(files={str(f.relative_to(p)):sha(f)for f in p.rglob('*')if f.is_file()}))

if __name__=='__main__':main()
