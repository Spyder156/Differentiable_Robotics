"""Portable side-by-side rollouts and model accounts with indexed real camera frames."""
import hashlib
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image

from plot_returns import NAMES
from report_returns import H, SEEDS, load, sha
from return_protocol import write


def camera(path, out):
    with np.load(path, allow_pickle=False) as z:
        imgs=z['frames'] if 'frames' in z else z['photos']
        times=z['frame_ticks'] if 'frames' in z else z['photo_ticks']
        h,w=imgs.shape[2:4]
        canvas=Image.new('RGB',(16*w,(len(times)+7)//8*h))
        for j,pair in enumerate(imgs):
            frame=Image.fromarray(np.concatenate(pair,axis=1))
            canvas.paste(frame,(j%8*2*w,j//8*h))
        out.parent.mkdir(parents=True,exist_ok=True)
        canvas.save(out,format='WEBP',lossless=True,method=1)
        return dict(ticks=times.tolist(),width=2*w,height=h,instruction=str(z['instruction']),launch=z['launch'].tolist())


def table(headers,rows):
    return '<table><thead><tr>'+''.join(f'<th>{escape(s)}</th>' for s in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table>'


def make(root=H,joint=False):
    base=root/('return_gate' if joint else 'return')
    scores=load(base/'outcomes.json');spec=load(base/'protocol.json')
    groups=scores['panels'];held=groups['all' if joint else 'reward_held']
    arms=spec['arms'] if joint else ['pg','bc','prior']
    data={};art={}
    for seed in SEEDS:
        for arm in arms:
            tag=arm if joint else ('return_prior' if arm=='prior' else f'return_{arm}_{seed}')
            cases=scores['cases'][f'{seed}/{arm}']
            for cid,r in cases.items():
                k=f'{tag}/{cid}' if not joint else f's{seed}/{arm}/{cid}'
                if k not in art:
                    trajectory=(base/'held'/f's{seed}'/arm if joint else root/'native/trials'/tag)/(cid+'.npz')
                    out=base/'media'/(k+'.webp')
                    meta=camera(trajectory,out);art[k]=dict(meta,image=str(out.relative_to(base)),goal=r['goal'],steps=r['steps'],
                        named=r['named'],lift=r['named_lift'],events=r['events'],drop=r['drop_reacquired'])
                data.setdefault(cid,{}).setdefault(str(seed),{})[arm]=k
    snapshots=[]
    if not joint:
        held_ids={r['id'] for r in spec['held_primary']}
        def example(left,right):
            for seed in SEEDS:
                for cid in held_ids:
                    p=scores['cases'][f'{seed}/pg'][cid];b=scores['cases'][f'{seed}/bc'][cid]
                    if (p['goal'],b['goal'])==(left,right):yield (cid,seed,0)
        def drop_examples():
            for seed in SEEDS:
                for cid in held_ids:
                    for arm in ('pg','bc','prior'):
                        for ev in scores['cases'][f'{seed}/{arm}'][cid]['events']:
                            if ev['drop_reacquisition']:yield (cid,seed,ev['next_lift'])
        for description,opts in [('Return-only success',example(1,0)),('Imitation-only success',example(0,1)),('Measured regrasp after a drop',drop_examples())]:
            options=sorted(opts,key=lambda v:hashlib.sha256(f'intention-return-examples-v1/{v[0]}/{v[1]}/{v[2]}'.encode()).hexdigest())
            if options:
                cid,seed,t=options[0]
                snapshots.append(dict(description=description,id=cid,seed=seed,tick=t))
    example_buttons=' '.join(f'<button type="button" onclick="jump({i})">{escape(r["description"])}</button>' for i,r in enumerate(snapshots))
    rows=[]
    for title,panel in [('Held short',groups['held_short']),('Withheld long',groups['long'])]+(
            [] if joint else [('Reward-source instructions',groups['reward_seen'])]):
        for mode in arms:
            vals=[panel['fits'][str(s)][mode] for s in SEEDS]
            rows.append([title,NAMES[mode],panel['unique_starts'],*[v['goals'] for v in vals],
                '/'.join(str(v['reacquired']) for v in vals),'/'.join(str(v['drop_reacquired']) for v in vals),
                '/'.join(str(v['named_target_cases']) for v in vals)])
    target=table(['Instruction group','Policy','Starts per fit','Goals · 11','Goals · 22','Goals · 33','Regrasp + lift · 11/22/33','Drop + regrasp · 11/22/33','Eligible · 11/22/33'],rows)
    costs=[]
    for k,v in scores['source'].items():
        costs.append([k,v['native_episodes'],v['goals'],v['discordant_pairs'],v['effective_updates'],v['nonzero_mixer_gradient'],
            f"{v['controls']:,}",f"{v['queries']:,}",f"{v['genuine_hazards'] if joint else v['demo_windows']:,}"])
    source=table(['Fit','Episodes','Goals','Opposite-goal pairs','Policy updates','Mixer gradients','Applied actions','Token draws',
            'Sampled clock choices' if joint else 'Matched demo windows'],costs)
    validation=scores.get('independent_source_layout',{})
    development=''
    if validation:
        vl=validation
        development='<p>On the 18 source instructions at independent layout 28, the original policy completed '+str(vl['return_prior']['goals'])+' tasks. The terminal-return fits scored '+', '.join(str(vl[f'return_pg_{v}']['goals']) for v in SEEDS)+'; the demonstration-only fits scored '+', '.join(str(vl[f'return_bc_{v}']['goals']) for v in SEEDS)+'. The final update was fixed in advance.</p>'
        development=development.replace('; the','. The')
    contrasts=[]
    for modes,c in held['comparisons'].items():
        a,b=modes.split('_minus_');p=c['pooled'];lo,hi=p['task_cluster_ci']
        contrasts.append([NAMES[a]+' versus '+NAMES[b],p['gains'],p['losses'],f"{100*p['effect']:+.1f}",
            f"{100*lo:+.1f} to {100*hi:+.1f}",f"{p['exact_initial']}/{p['n']}"])
    compare=table(['Paired comparison','Gained','Lost','Δ points','95% instruction interval','Identical reset fingerprints'],contrasts)
    title='When to replace an intention' if joint else 'What the final task reward teaches'
    lead=('Both adaptive policies sampled an intention and every eligible opening decision during training. On held starts, all five policies opened twice per complete 20 controls. The turn motor was also tested with fixed-ten timing and with a source-sampled clock.' if joint else
          'A single competent starting policy received either terminal task rewards from its own trajectories or ordered actions from source demonstrations. All three deterministic policies opened a new intention every ten applied controls.')
    cohort=('The 44 starts use 22 instructions and layouts 11 and 37.' if joint else 'The primary 44 starts use 22 instructions and layouts 16 and 46. A separate 36 starts use instructions seen during reward training.')
    body=f'''<header><a href="../index.html">Intention study</a><h1>{title}</h1><p>{lead}</p><p>{cohort} The twelve short instructions were excluded from reward fitting and had appeared in the original motor demonstrations. All ten long instructions were absent from both. Fit seeds 11, 22 and 33 share a single pretrained motor.</p></header>
    <section><h2>Official task completion</h2><a href="figures/held.pdf"><img src="figures/held.png" class="figure" alt="Official task success and paired differences"></a>{compare}<p>Each held start contributes once per fit. Intervals resample instructions, keeping both layouts and all fit seeds together. The original starting checkpoint is shared across all three comparisons.</p></section>
    <section><h2>Watch the same physical start</h2><p>The exterior and wrist cameras are synchronized by applied control tick. Each film stops at its own terminal state.</p><div class="controls">{example_buttons}</div><div class="controls"><label>Start <select id="case"></select></label><label>Fit seed <select id="seed"></select></label><button id="play">Play</button><label>Control <output id="time">0</output> <input id="scrub" type="range" min="0" value="0" step="1"></label></div><h3 id="instruction"></h3><div id="films"></div></section>
    <section><h2>Named-object behavior</h2>{target}<p>A regrasp requires at least three measured ticks of bilateral contact, three unheld ticks, then another three-tick hold that lifts the same task target at least 25 mm above reset. The stricter drop also requires a previous held lift and a fall of at least 10 mm while unheld. Eligibility requires an identifiable movable source object in an official placement clause. The policy saw camera and robot measurements only. These counts describe behavior on nominal starts.</p></section><section><h2>Actual training exposure</h2>{source}{development}<p>Each policy-gradient batch uses independent trajectory pairs from the same task and initial layout. Only the official final success difference enters the update. Every trainable issuer shares the same frozen camera encoder, ordered action generator and low-level executor.</p><a href="figures/source.pdf"><img class="figure" src="figures/source.png" alt="Measured source goals and differing-return pair counts"></a></section>
    <footer><a href="protocol.json">Frozen experiment</a> · <a href="outcomes.json">Per-case outcomes, costs and paired estimates</a> · <a href="../return.archived.json">Producer archive verification</a></footer>'''
    payload=json.dumps(dict(cases=data,media=art,arms=arms,names=NAMES,examples=snapshots),separators=(',',':')).replace('</','<\\/')
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+CSS+'</style><main>'+body+'</main><script>const D='+payload+';'+JS+'</script></html>'
    (base/'index.html').write_text(page)
    write(base/'reader_receipt.json',dict(html=sha(base/'index.html'),films=len(art),starts=len(data),dimensions='dual native cameras',
        outcomes=sha(base/'outcomes.json'),figures={p.name:sha(p) for p in sorted((base/'figures').glob('*'))}))


CSS="""*{box-sizing:border-box}body{margin:0;background:#fcfbf5;color:#172b2a;font:16px/1.5 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:2rem 1.25rem}h1{font:clamp(2.75rem,6vw,5rem)/1.03 Georgia,serif;margin:.7rem 0 1.2rem}h2{font:2rem/1.16 Georgia,serif;margin:0 0 1rem}header p,section p{max-width:86ch}section,footer{border-top:1px solid #a8b3a8;padding:1.5rem 0;margin-top:1.25rem;overflow-x:auto}a{color:#145d53}table{border-collapse:collapse;font-size:.85rem;min-width:570px}td,th{border-bottom:1px solid #d3d9cf;padding:.35rem .55rem;text-align:right}td:first-child,th:first-child{text-align:left}th{font-weight:600;background:#eef1e7}img.figure{max-width:100%;height:auto}.controls{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}.controls select,.controls button{font:inherit;padding:.3rem}#films{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:.75rem}.film canvas{width:100%;height:auto;image-rendering:pixelated;display:block}.film small{display:block;line-height:1.3;margin-top:.4rem}.film h4{margin:.4rem 0}output{font-variant-numeric:tabular-nums}"""
JS="""
const el=id=>document.getElementById(id),cs=el('case'),ss=el('seed'),bar=el('scrub');
let cards=[],timer=null;
Object.keys(D.cases).sort().forEach(k=>cs.add(new Option(k,k)));
['11','22','33'].forEach(k=>ss.add(new Option(k,k)));
function pause(){clearInterval(timer);timer=null;el('play').textContent='Play'}
function draw(){const t=+bar.value;el('time').textContent=t;
 for(const [m,c,txt,img] of cards){if(!img.naturalWidth)continue;let i=0;while(i+1<m.ticks.length&&m.ticks[i+1]<=t)i++;
 c.getContext('2d').drawImage(img,(i%8)*m.width,Math.floor(i/8)*m.height,m.width,m.height,0,0,m.width,m.height);
 let q=m.launch.filter(x=>x<=t).at(-1);
 txt.textContent='Image '+m.ticks[i]+' · last opening '+q+' · '+(m.goal?'goal reached':'goal missed')+' at '+m.steps+' · '+m.launch.length+' queries'+(m.drop?' · drop and regrasp':(m.events.length?' · regrasp and lift':(m.lift?' · held lift':'')));}}
function reload(){pause();el('films').replaceChildren();cards=[];
 const rows=D.cases[cs.value][ss.value];
 for(const mode of D.arms){const m=D.media[rows[mode]],card=document.createElement('article'),h=document.createElement('h4'),c=document.createElement('canvas'),txt=document.createElement('small'),img=new Image();card.className='film';h.textContent=D.names[mode];c.width=m.width;c.height=m.height;card.append(h,c,txt);el('films').append(card);cards.push([m,c,txt,img]);img.onload=draw;img.src=m.image;el('instruction').textContent=m.instruction;}
 bar.max=Math.max(...cards.map(x=>x[0].steps));bar.value=0;draw();}
function jump(i){const e=D.examples[i];cs.value=e.id;ss.value=e.seed;reload();bar.value=e.tick;draw()}
cs.onchange=ss.onchange=reload;bar.oninput=draw;el('play').onclick=()=>{if(timer){pause();return}el('play').textContent='Pause';timer=setInterval(()=>{if(+bar.value>=+bar.max){pause();return}bar.value=Math.min(+bar.max,+bar.value+2);draw()},75)};reload();
"""

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--joint',action='store_true')
    make(joint=p.parse_args().joint)
