"""Export the prospective timing evidence with all held-out prefixes and native endpoints."""
import argparse
from html import escape
import json
from pathlib import Path
import numpy as np

from evaluate import indexed, prefix_features, read_rows
from timing import STEPS, MODELS, grouped
from visuals import image_bytes, display_interval


def make(root):
    subset=root/'timing'
    stats=json.loads((subset/'analysis/outcomes.json').read_text())
    thresholds=json.loads((subset/'lock/freeze.json').read_text())['thresholds']
    rows=indexed(read_rows(subset/'test.jsonl'));groups=grouped(rows)
    selected=read_rows(subset/'lock/decisions.jsonl')
    choices={(r['trial_id'],r['policy']):r['lift_step'] for r in selected if r['mode']=='sequential'}
    methods=(*MODELS,'aperture')
    score={m:{k:float(v['score']) for k,v in indexed(read_rows(subset/'scores'/f'{m}_test.jsonl')).items()} for m in MODELS}
    score['aperture'],_=prefix_features(rows,subset)
    native=read_rows(subset/'native_outcomes.jsonl')
    result={(r['trial_id'],int(r['lift_step'])):r for r in native}
    episodes=[]
    for tid,trial in sorted(groups.items()):
        frames=[];out=[]
        for t in STEPS:
            key=trial['ids'][t]
            with np.load(subset/rows[key]['path'],allow_pickle=False) as f:frames+=image_bytes(f['rgb'][int(f['decision_idx'])])
        for t in (0,*STEPS):
            r=result[tid,t]
            with np.load(subset/'native'/r['frames_path'],allow_pickle=False) as f:im=image_bytes(f['rgb'][-1])[0]
            out.append([int(r['success']),im,r['steps']])
        episodes.append(dict(id=tid,group=trial['group'],frames=frames,native=out,
                       scores={m:[score[m][trial['ids'][t]] for t in STEPS] for m in methods},
                       choice={m:choices[tid,m] for m in methods}))
    h='<tr>'+''.join('<th>'+x+'</th>' for x in ['Policy','Decision rule','Success','Calls','Timing gain vs same IDs at step 5, pp [95%]','Gain vs uniform at same times, pp [95%]'])+'</tr>'
    for r in stats['results']:
        if r['mode']=='same_ids_force5':continue
        vals=[r['policy'],r['mode'],f"{r['successes']}/{r['trials']}",str(r['calls']),
              display_interval(r['gain_vs_same_ids_fixed5']),display_interval(r['gain_vs_same_clock_marginals'])]
        h+='<tr>'+''.join('<td>'+escape(x)+'</td>' for x in vals)+'</tr>'
    lookup={(r['policy'],r['mode']):r for r in stats['results']}
    geom,free,ap=[lookup[k,'sequential'] for k in [*MODELS[:2],'aperture']]
    shadow=lookup[MODELS[0],'same_ids_force5'];n=stats['trials']
    archive=json.dumps(dict(trials=episodes,thresholds=thresholds,methods=methods),separators=(',',':')).replace('<','\\u003c')
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>When to refresh · four causal lift decisions</title>
<style>body{{font:16px/1.55 system-ui;color:#18312c;background:#f7f7f1;margin:0}}main{{max-width:1120px;margin:auto;padding:32px 18px 64px}}h1,h2{{font-family:Georgia,serif;line-height:1.12}}h1{{font-size:clamp(2.1rem,4vw,3.3rem)}}p{{max-width:85ch}}.strip{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}}.five{{grid-template-columns:repeat(5,minmax(0,1fr))}}figure{{margin:0;background:#fff;border:1px solid #cedbd3;padding:6px;border-radius:6px}}img{{width:100%;display:block}}figcaption,small{{font-size:13px}}.picked{{outline:3px solid #25805a}}.late{{opacity:.58}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:7px 9px;border-bottom:1px solid #cedbd3;text-align:left}}th{{background:#e3ede4}}select{{padding:6px;max-width:100%;font:inherit}}label{{display:inline-block;margin:4px 14px 7px 0}}@media(max-width:600px){{main{{padding:18px 9px}}.strip,.five{{gap:3px}}figure{{padding:2px}}figcaption{{font-size:10px}}}}</style>
<main><h1>When should the grasp plan change?</h1><p>Four post-closure observations offer a single opportunity to refresh the plan. Each gate stops at its first threshold crossing. Validation fixes the threshold; the prospective test set contains {n} fresh perturbations across {stats['groups']} held-out base scenes.</p>
<p>The INERTIA geometric first-crossing policy solved <b>{geom['successes']}/{n}</b> with {geom['calls']} refreshes. The free value gate solved <b>{free['successes']}/{n}</b> with {free['calls']}, and finger aperture solved <b>{ap['successes']}/{n}</b> with {ap['calls']}. Forcing step 5 on the geometric policy’s exact selected episodes solved <b>{shadow['successes']}/{n}</b>.</p>
<h2>Inspect a prospective trajectory</h2><label>Base episode <select id="episode"></select></label><label>Score function <select id="method"></select></label><p id="result"></p><div id="prefix" class="strip"></div>
<small>After a refresh, later cameras on the continuing trajectory are counterfactual. Faded panels appear only for retrospective inspection.</small>
<h2>Native outcomes for the same initial scene</h2><p>The same scripted correction and placement controllers are used in every branch. The corrective destination is obtained from the simulator’s mug pose. The terminal frames come from five physically executed continuations.</p><div id="ends" class="strip five"></div>
<h2>Did choosing the time matter?</h2><p>Changing only the refresh time changed native success in {stats['refresh_time_changes_outcome']}/{n} episodes. Some refresh time can rescue {stats['would_benefit_somewhere']} episodes that fail under continuation. The oracle can solve {stats['best_unconstrained']}/{n}; continuation alone solves {stats['never']}/{n}.</p><div class="scroll"><table>{h}</table></div>
<p>Timing gain holds fixed the episode IDs selected by the policy and moves their refresh to step 5. This secondary intervention separates placement from selection. Uniform scheduling holds fixed the observed marginal frequency of every refresh time and the no-call rate. Intervals resample the held-out base scenes.</p>
<script type="application/json" id="archive">{archive}</script><script>
const A=JSON.parse(document.getElementById('archive').textContent);const el=k=>document.getElementById(k);const steps=[1,3,5,8];for(const [i,e] of A.trials.entries())el('episode').add(new Option(e.id+' · scene '+e.group,i));for(const m of A.methods)el('method').add(new Option(m,m));
function frame(host,src,title,kind=''){{const f=document.createElement('figure'),im=document.createElement('img'),cap=document.createElement('figcaption');f.className=kind;im.src=src;im.alt=title;cap.textContent=title;f.append(im,cap);host.append(f);}}
function update(){{const e=A.trials[Number(el('episode').value)],m=el('method').value,t=e.choice[m],v=e.scores[m],thr=A.thresholds[m+'_sequential'][0];el('result').textContent=(t?'First refresh at step '+t:'Continued without refreshing')+' · validation threshold '+thr.toFixed(3);el('prefix').replaceChildren();el('ends').replaceChildren();
steps.forEach((s,i)=>frame(el('prefix'),e.frames[i],'Lift '+s+' · score '+v[i].toFixed(3),t===s?'picked':(t&&s>t?'late':'')));[0,...steps].forEach((s,i)=>frame(el('ends'),e.native[i][1],(s?'Refresh at '+s:'Continue')+' · '+(e.native[i][0]?'success':'failure'),s===t?'picked':''));}}el('episode').onchange=update;el('method').onchange=update;update();</script></main></html>'''
    dst=subset/'report';dst.mkdir(exist_ok=True)
    (dst/'timing-report.html').write_text(page)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch'));make(p.parse_args().root)
