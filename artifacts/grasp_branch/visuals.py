"""Build a portable paper figure and offline viewer of paired native interventions."""
import argparse
import base64
from collections import defaultdict
from html import escape
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import read_rows, indexed, uniform


def image_bytes(frames):
    frames=np.asarray(frames)
    if frames.ndim==3:frames=frames[None]
    if frames.ndim!=4 or frames.shape[-1]!=3 or frames.dtype!=np.uint8:
        raise ValueError(f'Invalid archived RGB array {frames.shape}, {frames.dtype}')
    items=[]
    for frame in frames:
        im=Image.fromarray(frame)
        buf=io.BytesIO();im.save(buf,'WEBP',quality=82)
        items.append('data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode())
    return items


def branch_frames(row, root):
    f=row.get('frames_path')
    if not f:return []
    p=root/f
    if p.suffix=='.npz':
        with np.load(p,allow_pickle=False) as z:
            for k in ('rgb','branch_rgb','frames'):
                if k in z: return image_bytes(z[k])
        raise ValueError(f'No RGB frames in {p}')
    if p.suffix=='.npy':return image_bytes(np.load(p,allow_pickle=False))
    with Image.open(p) as im:
        return image_bytes(np.asarray(im.convert('RGB')))


def native_type(d):
    if d['gain']>0:return 'Refresh helped'
    if d['gain']<0:return 'Refresh harmed'
    return 'Both succeeded' if d['continue_success'] else 'Both failed'


def select_examples(trials, count):
    grouped=defaultdict(list)
    for r in trials:grouped[native_type(r)].append(r)
    selected=[]
    for k in ['Refresh helped','Refresh harmed','Both succeeded','Both failed']:
        group=sorted(grouped[k],key=lambda r:uniform(r['id'],'examples'))
        selected+=group[:count]
    return selected


def display_interval(v):
    if v[1] is None:return '—'
    return f'{v[0]*100:+.1f} [{v[1]*100:+.1f}, {v[2]*100:+.1f}]'


def build(args):
    summary=json.loads((args.analysis/'outcomes.json').read_text())
    lock=json.loads((args.lock/'freeze.json').read_text())
    decisions=read_rows(args.lock/'decisions.jsonl')
    trials=read_rows(args.analysis/'paired_trials.jsonl')
    manifest=indexed(read_rows(args.test))
    native={(str(r['id']),int(r['replan'])):r for r in read_rows(args.outcomes)}
    choices=defaultdict(dict)
    scores=defaultdict(list)
    for r in decisions:
        if r['mode']=='calibrated' and r['budget']==.5:
            scores[r['policy']].append(r['score'])
            choices[r['id']][r['policy']]=dict(replan=r['replan'],score=r['score'])
    examples=[]
    for r in select_examples(trials,args.per_stratum):
        key=r['id']
        with np.load(args.dataset/manifest[key]['path'],allow_pickle=False) as f:
            j=int(f['decision_idx']) if 'decision_idx' in f else int(manifest[key]['decision_idx'])
            inds=np.unique(np.linspace(0,j,16).round().astype(int))
            prefix=image_bytes(f['rgb'][inds])
            width=(abs(float(f['proprio'][j,6]-f['proprio'][j,7]))*1000)
            last=float(f['prev_action'][j,6])
        by_method={}
        for method,c in choices[key].items():
            arr=np.array(scores[method])
            percentile=100*(np.mean(arr<c['score'])+.5*np.mean(arr==c['score']))
            by_method[method]={'call':c['replan'],'rank':round(percentile)}
        examples.append(dict(id=key,group=r['group'],type=native_type(r),prefix=prefix,prefix_t=inds.tolist(),
                        branches=[branch_frames(native[key,i],args.frames_root) for i in (0,1)],
                        outcome=[r['continue_success'],r['replan_success']],width=round(width,1),last=last,choices=by_method))
    if not examples:raise ValueError('No prospective trials available')
    def table(mode,budget):
        rows=[r for r in summary['results'] if (r['mode']==mode and r['budget']==budget) or r['mode']=='constant']
        rows.sort(key=lambda r:(r['mode']=='constant',r['policy']))
        body=''
        for r in rows:
            cells=[r['policy'],f"{r['successful']}/{r['trials']}",f"{r['calls']}/{r['trials']}",
                   str(r['benefit_captured']),str(r['harm_incurred']),str(r['oracle_at_calls']),display_interval(r['gain_vs_uniform'])]
            body+='<tr>'+''.join('<td>'+escape(x)+'</td>' for x in cells)+'</tr>'
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in ['Policy','Native successes','Refreshes','Useful calls','Harmful calls','Oracle wins at cost','Gain vs uniform, pp [95%]'])+'</tr></thead><tbody>'+body+'</tbody></table></div>'
    s=summary;n=s['trials']
    heading=f'{n} prospective grasp attempts across {s["groups"]} held-out initial scenes'
    meta=dict(examples=examples)
    label1,label2='inertia_geometry_both','inertia_value_both'
    primary={r['policy']:r for r in summary['results'] if r['mode']=='exact_budget' and r['budget']==.5}
    headline=''
    if label1 in primary and label2 in primary and 'aperture' in primary:
        geom,free,grip=(primary[name] for name in (label1,label2,'aperture'))
        pair_key=' minus '.join(sorted([label1,label2],reverse=True))
        diff=summary['primary_pairs'][pair_key]
        if pair_key.startswith(label2):diff=[-diff[0],None if diff[2] is None else -diff[2],None if diff[1] is None else -diff[1]]
        headline=(f"<h2>Primary comparison at equal cost</h2><p>With {geom['calls']} refreshes each, the geometric gate succeeded on <b>{geom['successful']}/{n}</b> attempts, the free value gate on <b>{free['successful']}/{n}</b>, and the measured-aperture rule on <b>{grip['successful']}/{n}</b>. "
                  f"The geometric gate’s paired gain over the free gate is {display_interval(diff)} percentage points. An oracle with this exact budget can solve {geom['oracle_at_calls']}/{n}.</p>")
    content=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grasp recovery · prospective interventions</title>
<style>
:root{{--ink:#18312c;--bg:#f7f7f1;--line:#cddbd2;--accent:#21604c;--muted:#4c6059}}*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:36px 22px 62px}}h1,h2{{font-family:Georgia,serif;line-height:1.1}}h1{{font-size:clamp(2.1rem,5vw,3.8rem);margin:0}}h2{{margin:1.6em 0 .45em;font-size:1.85rem}}p{{max-width:85ch}}
.stats{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}.stat,.card{{border:1px solid var(--line);background:white;border-radius:9px;padding:14px}}.stat b{{display:block;font-size:1.9em;line-height:1.2}}
.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:#fff;font-size:14px}}td,th{{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line)}}th{{background:#e6eee7}}
.cams{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}figure{{margin:0}}figure img{{width:100%;display:block;image-rendering:auto;border-radius:5px}}figcaption,small{{color:var(--muted)}}select,button{{font:inherit;padding:6px 10px}}label{{display:block;margin:10px 0}}.control{{display:flex;align-items:center;gap:12px}}input{{flex:1;accent-color:var(--accent)}}details{{margin:.8em 0}}summary{{cursor:pointer;font-weight:600}}.choices{{display:flex;flex-wrap:wrap;gap:8px}}.choices span{{padding:4px 9px;background:#e6eee7;border-radius:5px;font-size:13px}}
@media(max-width:620px){{.stats{{grid-template-columns:repeat(2,1fr)}}.cams{{gap:5px}}main{{padding:22px 10px}}figcaption{{font-size:12px}}}}
</style><main><h1>When does refreshing the grasp plan help?</h1><p>{escape(heading)}. Decisions were recorded before evaluating the held-out outcomes. Each prefix contributes two native simulator executions from the same decision state.</p>
<div class="stats">{''.join(f'<div class="stat"><b>{s[k]}</b>{t}</div>' for k,t in [('benefit','Refresh helped'),('harm','Refresh harmed'),('both_success','Both succeeded'),('both_fail','Both failed')])}</div>
<p><b>Executor.</b> {escape(args.executor)}</p>{headline}
<h2>One decision, two physical outcomes</h2><p>The prefix is available to every policy. Continue and refresh share that prefix, then execute independently in LIBERO. Examples are selected by a fixed hash within each observed outcome category.</p>
<div class="card"><label for="trial">Recorded attempt <select id="trial"></select></label><div id="context"></div><div class="cams" id="cams"></div><div class="control"><button id="play">Play</button><input type="range" min="0" max="100" value="0" id="step" aria-label="Playback phase"><small id="phase"></small></div><p><b>Calibrated policy decisions</b></p><div class="choices" id="choices"></div><small>Percentiles give score ranks among held-out prefixes. Calibrated decisions use thresholds fixed on validation.</small></div>
<h2>Equal call budget</h2><p>Each scored policy allocates the same number of refreshes to a batch of blinded prefixes. The last column measures success difference from uniform allocation at that policy’s realized budget. Intervals resample base initial scenes. Constant controls show the two endpoints.</p>{table('exact_budget',.5)}
<h2>Decisions on one arriving episode</h2><p>Each gate was calibrated to use half of its validation calls. Its held-out action frequency is measured directly.</p>{table('calibrated',.5)}
<details><summary>Budget sensitivity on the same native trials</summary>{''.join(f'<h3>{int(b*100)}% exact allocation</h3>'+table('exact_budget',b) for b in (.25,.75))}</details>
<h2>Limits of the experiment</h2><p>The oracle can solve {s['oracle']}/{n} attempts by looking at both outcomes. The number of useful refresh opportunities is {s['benefit']}. Variants of an initial scene can be correlated. The experiment measures routing at a prescribed early-lift decision. Claims about unconstrained boundary timing, additional manipulation tasks, or natural miss frequencies require separate evidence.</p>
<details><summary>Provenance</summary><dl><dt>Decision lock</dt><dd>{escape(lock['frozen_utc'])}</dd><dt>Scores and choices</dt><dd style="overflow-wrap:anywhere">{escape(lock['decisions_sha256'])}</dd><dt>Native outcomes</dt><dd style="overflow-wrap:anywhere">{escape(s['native_sha256'])}</dd></dl></details>
<script type="application/json" id="archive">{json.dumps(meta,separators=(',',':')).replace('<',chr(92)+'u003c')}</script>
<script>
const examples=JSON.parse(document.querySelector('#archive').textContent).examples;
const el=id=>document.getElementById(id); let active=0,timer;
for (let i=0;i<examples.length;i++){{const o=document.createElement('option');o.value=i;o.textContent=examples[i].type+' · '+examples[i].id;el('trial').append(o);}}
function draw(){{const e=examples[active],fraction=Number(el('step').value)/100; el('cams').replaceChildren();
for (const [k,frames] of [e.prefix,...e.branches].entries()){{const f=document.createElement('figure');if(frames.length){{const im=document.createElement('img');
const idx=k===0?Math.round(Math.min(1,2*fraction)*(frames.length-1)):Math.round(Math.max(0,2*fraction-1)*(frames.length-1));
im.src=k>0&&fraction<.5?e.prefix[Math.round(2*fraction*(e.prefix.length-1))]:frames[idx];im.alt=['Observed prefix','Continue rollout','Refresh rollout'][k];f.append(im);}}
const cap=document.createElement('figcaption');cap.textContent=k===0?'Observed prefix':(k===1?'Continue':'Refresh')+' · '+(e.outcome[k-1]?'success':'failure')+(frames.length?'':' · frames unavailable');f.append(cap);el('cams').append(f);}}
el('phase').textContent=fraction<.5?'Observed prefix':'After decision';}}
function pick(){{active=Number(el('trial').value);el('step').value=50;const e=examples[active];el('context').textContent='Base scene '+e.group+' · measured finger separation '+e.width+' mm · previous gripper command '+e.last.toFixed(2);el('choices').replaceChildren();
for(const [name,c] of Object.entries(e.choices)){{const r=document.createElement('span');r.textContent=name+' · '+(c.call?'refresh':'continue')+' · '+c.rank+'th percentile';el('choices').append(r);}}draw();}}
el('play').onclick=()=>{{if(timer){{clearInterval(timer);timer=null;el('play').textContent='Play';return;}}if(+el('step').value>=100)el('step').value=0;el('play').textContent='Pause';
timer=setInterval(()=>{{el('step').value=+el('step').value+2;draw();if(+el('step').value>=100)el('play').click();}},130);}};el('trial').onchange=pick;el('step').oninput=draw;pick();
</script></main></html>'''
    args.out.mkdir(parents=True,exist_ok=True)
    view=args.out/'prospective-report.html'
    view.write_text(content)
    # A portable static plate keeps real recorded observations and raw task outcomes adjacent.
    rows=[next(e for e in examples if e['type']==k) for k in dict.fromkeys(e['type'] for e in examples)]
    def font(size):
        try:return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError:return ImageFont.load_default()
    plate=Image.new('RGB',(1080,95+len(rows)*205),'#f7f7f1');draw=ImageDraw.Draw(plate)
    draw.text((24,14),'Paired grasp-plan interventions',font=font(26),fill='#18312c')
    for x,text in zip((24,284,544,804),('Post-closure prefix','Continue endpoint','Refresh endpoint','Native outcomes')):
        draw.text((x,59),text,font=font(17),fill='#324d43')
    for j,e in enumerate(rows):
        y=87+j*205
        for i,src in enumerate([e['prefix'][-1],*(b[-1] if b else None for b in e['branches'])]):
            if src:
                im=Image.open(io.BytesIO(base64.b64decode(src.split(',',1)[1]))).convert('RGB')
                im=im.resize((176,176),Image.Resampling.BICUBIC);plate.paste(im,(24+i*260,y))
        draw.text((804,y+9),e['type'],font=font(20),fill='#18312c')
        draw.text((804,y+50),f"Continue {e['outcome'][0]}  ·  Refresh {e['outcome'][1]}",font=font(15),fill='#324d43')
        draw.text((24,y+178),e['id'],font=font(13),fill='#324d43')
    plate.save(args.out/'paired-grasp-interventions.png')
    print(view,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','test','outcomes','frames-root','lock','analysis','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--executor',required=True)
    p.add_argument('--per-stratum',type=int,default=3)
    build(p.parse_args())
