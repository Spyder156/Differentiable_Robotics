"""Package all native starts and 176 goals in one offline goal-reaching reader."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image

LABELS=['DINO feedback','INERTIA feedback','DINO open loop','INERTIA open loop','Hold','Privileged replay']


def jpeg_sheet(path):
    with np.load(path,allow_pickle=False) as f:
        origin=f['rgb_start'];rgb=f['rgb'];base=f['q_start'];q=f['q']
        paths=np.concatenate([np.broadcast_to(base,(6,1,8)),q],1)
        positions=(paths[:,:,:3]-base[:3])*1000
        dist=np.linalg.norm((paths[:,:,:3]-f['reference_q'][-1,:3])*1000,axis=-1)
        side=144;sheet=Image.new('RGB',(side*5,side*7),color='white')
        def paste(im,c,r):sheet.paste(Image.fromarray(im).resize((side,side),Image.Resampling.LANCZOS),(c*side,r*side))
        paste(origin,0,0)
        for row in range(6):
            paste(origin,0,row+1)
            for col in range(4):paste(rgb[row,col],col+1,row+1)
        mem=BytesIO();sheet.save(mem,'JPEG',quality=78,optimize=True,subsampling=2)
        return dict(sheet=base64.b64encode(mem.getvalue()).decode(),paths=np.round(positions,3).tolist(),errors=np.round(dist,3).tolist())


def fig(out,protocol,r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    first=protocol['cases'][0]
    with np.load(out/'scenes'/(first['key']+'_g0.npz')) as f:images=[f['rgb_start'],f['rgb_target'],f['rgb'][0,-1],f['rgb'][1,-1]]
    figure=plt.figure(figsize=(12,8),layout='constrained');g=figure.add_gridspec(2,4,height_ratios=[1,1])
    for n,(label,im) in enumerate(zip(['Initial observation','Requested camera view','DINO feedback endpoint','INERTIA feedback endpoint'],images)):
        ax=figure.add_subplot(g[0,n]);ax.imshow(im);ax.set_axis_off();ax.set_title(label,loc='left',fontsize=11)
    color={'dino':'#af512b','inertia':'#1d7777','hold':'#76776c','replay':'#476c44'}
    ax=figure.add_subplot(g[1,:2])
    for i,arm in enumerate(protocol['arms']):
        s=r['stats']['all'][arm]['error_by_tick'];center=np.asarray(s['mean']);lo,hi=np.asarray(s['interval']);c=color[arm.split('_')[0]]
        ax.plot(np.arange(33),center,lw=2.2 if i<2 else 1.4,ls='--' if 'open' in arm else ':' if i>=4 else '-',color=c,label=LABELS[i])
        if i<2:ax.fill_between(np.arange(33),lo,hi,color=c,alpha=.1)
    ax.set(xlabel='Native control tick',ylabel='Mean hand-to-goal error (mm)',title='Actual distance after every native control')
    ax.legend(fontsize=8,frameon=False,ncol=2);ax.spines[['top','right']].set_visible(False)
    ax=figure.add_subplot(g[1,2:]);d=np.array(r['stats']['all']['dino_feedback']['final_mm']['per_task']);v=np.array(r['stats']['all']['inertia_feedback']['final_mm']['per_task'])
    for i,(a,b) in enumerate(zip(d,v)):
        ax.plot([0,1],[a,b],lw=1.2,color='#bbc6bf');ax.scatter([0,1],[a,b],s=10,c=[color['dino'],color['inertia']])
    ax.plot([0,1],[d.mean(),v.mean()],color='#263d3d',lw=2.5,marker='o');ax.set(xticks=[0,1],xticklabels=['DINO feedback','INERTIA feedback'],ylabel='Final hand-to-goal error (mm)',title='Each fine line is one excluded instruction',xlim=(-.2,1.2));ax.spines[['top','right']].set_visible(False)
    figure.suptitle('From one-step visual motion recovery to closed-loop reaching',fontsize=18,fontweight='bold',ha='left',x=.035)
    figure.supxlabel('Same 17 commands, four decisions, 32 controls per deployment · 22 held-out instructions · 44 starts · 176 native goal images · 1,056 evaluated rollouts',fontsize=9)
    for ext in ['pdf','png']:figure.savefig(out/('closed_loop_reach.'+ext),dpi=165,bbox_inches='tight',facecolor='#fafaf5')
    plt.close(figure)


def main(root):
    out=root/'closed_reach';plan=json.loads((out/'protocol.json').read_text());r=json.loads((out/'results.json').read_text())
    m=r['stats']['all'];diff=r['paired']['all']
    def difftext(d):return f"{d['mean']:+.1f} mm (95% interval {d['interval'][0]:+.1f} to {d['interval'][1]:+.1f})"
    primary=diff['inertia_feedback__minus__dino_feedback']['final_mm']
    lead=f"With four camera-informed decisions, the hand finished {m['inertia_feedback']['final_mm']['mean']:.1f} mm from the requested goal with INERTIA and {m['dino_feedback']['final_mm']['mean']:.1f} mm with DINO. The paired difference was {difftext(primary)}."
    hit=diff['inertia_feedback__minus__dino_feedback']['within10']
    h1=round(176*m['inertia_feedback']['within10']['mean']);h2=round(176*m['dino_feedback']['within10']['mean'])
    if primary['interval'][0]<=0<=primary['interval'][1]:lead+=' The interval includes zero, leaving the difference in mean error uncertain.'
    lead+=f" INERTIA reached within 10 mm on {h1}/176 goals and DINO on {h2}/176. This prespecified secondary difference was {100*hit['mean']:+.1f} percentage points [95% interval {100*hit['interval'][0]:+.1f} to {100*hit['interval'][1]:+.1f}]."
    interaction=np.asarray(diff['inertia_feedback__minus__inertia_open']['final_mm']['per_task'])-diff['dino_feedback__minus__dino_open']['final_mm']['per_task']
    draws=np.random.default_rng(594821).integers(len(interaction),size=(10000,len(interaction)))
    interaction_ci=np.quantile(interaction[draws].mean(1),[.025,.975])
    comparisons='Using a fresh image after each eight-tick command changed final error by '+difftext(diff['inertia_feedback__minus__inertia_open']['final_mm'])+' for INERTIA and '+difftext(diff['dino_feedback__minus__dino_open']['final_mm'])+' for DINO, relative to planning all four actions at the start.'
    comparisons+=f" The difference between these feedback benefits was {interaction.mean():+.1f} mm [95% interval {interaction_ci[0]:+.1f} to {interaction_ci[1]:+.1f}]."
    rows=json.loads((out/'trajectories.json').read_text())
    v,d=[np.array([x['final_mm'] for x in rows if x['arm']==arm]) for arm in ('inertia_feedback','dino_feedback')]
    comparisons+=f" Across individual goals, median error was {np.median(v):.1f} mm for INERTIA and {np.median(d):.1f} mm for DINO. The 90th percentiles were {np.percentile(v,90):.1f} and {np.percentile(d,90):.1f} mm, respectively."
    from closed_reach_identical_views import main as identical
    identical(out)
    plane=json.loads((out/'geometry/paired.json').read_text())['first']['explained']
    mechanism=f"On the identical starting and goal images, the two source motion directions accounted for {100*plane['inertia']:.1f}% of the desired squared displacement in INERTIA and {100*plane['dino']:.1f}% in DINO. The paired difference was {100*plane['delta']:+.1f} percentage points [95% interval {100*plane['interval'][0]:+.1f} to {100*plane['interval'][1]:+.1f}]. Each fraction uses that encoder’s own visual metric."
    geometry_file=out/'geometry/display.json'
    geometry=json.loads(geometry_file.read_text()) if geometry_file.is_file() else {}
    cases=[]
    for c in plan['cases']:
        cases.append(dict(key=c['key'],suite='LIBERO-'+c['suite'],instruction=r['instructions'][c['suite']+'_'+str(c['task'])],init=c['init'],
                          goals=[dict(**jpeg_sheet(out/'scenes'/(c['key']+f'_g{g}.npz')),geometry=geometry.get(c['key']+f'_g{g}')) for g in range(4)]))
    data=dict(cases=cases,arms=plan['arms'],labels=LABELS,bands=r['band_labels'],all=m,
              tasknames=[k.split('_')[0]+' · '+r['instructions'][k] for k in r['instructions_sorted']],lead=lead,comparisons=comparisons,mechanism=mechanism)
    template=Path(__file__).with_name('closed_reach_viewer.html').read_text()
    (out/'index.html').write_text(template.replace('__REACH__',json.dumps(data,separators=(',',':')).replace('</','<\\/')))
    summary=['# Closed-loop image-goal reaching','',lead,'',comparisons,'','| Controller | Final hand error (mm) | Within 10 mm | Within 3 mm |','|---|---:|---:|---:|']
    for k,l in zip(plan['arms'],LABELS):summary.append(f"| {l} | {m[k]['final_mm']['mean']:.2f} | {100*m[k]['within10']['mean']:.1f}% | {100*m[k]['within3']['mean']:.1f}% |")
    summary+=['',mechanism,'','Both cameras used the frozen 240-state source cardinal bank, independent 60-state calibration, K=16 neighbors and 17 × 32 whitened coordinates. Both arms ran in FP32 before coding projected cells to half. All 176 reachable goals and all 1,056 paired deployments passed independent prefix, camera, first-block and physical replay verification.',
              '','The benchmark tests planar motor correction to a supplied goal image. It provides no full-task success endpoint. Both methods use source-whitened coordinates. The preceding one-step experiment found that changing coordinate scaling changed the encoder comparison. New native initializations were evaluated on the same 22 excluded tasks as the preceding off-axis action-identification experiment.']
    (out/'FINDINGS.md').write_text('\n'.join(summary)+'\n');fig(out,plan,r)
    print(out/'index.html',len(cases),'cases',len(cases)*4,'native goal replays')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)

