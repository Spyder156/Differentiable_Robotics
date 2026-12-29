"""Archive inspectable native films and the exact historical slots each mode used."""
import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from score import MODES, read


EXAMPLES = [('object',2,20,11), ('10',8,38,33)]
NAMES = dict(full='All earlier tokens revised',prefix='Earlier slots use their window prefixes',
             attention='Three tokens chosen by attention', donor='Three from a source episode')


def frames(rgb):
    out=[]
    for frame in rgb:
        buf=io.BytesIO()
        Image.fromarray(frame).save(buf,format='WEBP',quality=77)
        out.append('data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode())
    return out


def movies(root):
    examples=[]
    for suite,task,init,seed in EXAMPLES:
        experiment={}; name=None
        for mode in MODES:
            with np.load(root/'native'/f'{suite}_t{task:02d}_i{init:02d}_{mode}_{seed}.npz') as z:
                name=str(z['task_name']).replace('_',' ')
                experiment[mode]=dict(ticks=z['frames'].tolist(),images=frames(z['rgb']),
                    launches=z['launch'].tolist(),success=bool(z['success']),
                    attention=z['decoder_attention'].round(5).tolist(),
                    revisions=z['revision_rms'].round(5).tolist(),selected=z['selected_slots'].tolist())
        examples.append(dict(name=name,suite=suite,task=task,init=init,seed=seed,clips=experiment))
    return examples


def render(root):
    study=read(root/'scores.json'); plots=movies(root)
    padding={}
    for a,b in [('full','prefix'),('attention','donor')]:
        runs=[r for r in study['prefixes'] if (r['left'],r['right'])==(a,b)]
        d=[r['first_command_difference'] for r in runs]
        padding[a+'_vs_'+b]=dict(pairs=len(d),tick_zero=d.count(0),
            before_tick20=sum(t is not None and t<20 for t in d),
            from_tick20=sum(t is not None and t>=20 for t in d),same_until_end=d.count(None))
    components=[]
    for key,label in [('full_vs_prefix','Recompute with all 12 slots vs each slot’s window prefix'),
                      ('attention_vs_donor','Attention vs same-age source slots'),
                      ('attention_vs_full','Attention vs revise all')]:
        table=study['paired'][key]
        row=[f'<th>{label}</th>']
        for domain in ('familiar','excluded'):
            d=table[domain]; a,b=d['successes'].values(); lo,hi=d['task_interval']
            row.append(f'<td>{a} vs {b} of {d["seeded_executions"]}</td>'
                       f'<td>{d["left_only"]} / {d["right_only"]}</td>'
                       f'<td>{d["delta"]*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]</td>')
        components.append('<tr>'+''.join(row)+'</tr>')
    grids=[]
    for mode,name in NAMES.items():
        grids.append(f'<article id="{mode}"><h3>{html.escape(name)}</h3><img alt="Native exterior camera">'
                     '<div class="note"></div><div class="slots"></div></article>')
    opts=''.join(f'<option value="{k}">{html.escape(v["name"])}</option>' for k,v in enumerate(plots))
    body="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Which earlier observations should an action model revise?</title>
<style>
*{box-sizing:border-box}body{margin:42px auto;max-width:1180px;padding:0 18px;background:#f6f5ef;color:#173135;font:16px/1.5 system-ui}h1,h2{font:600 2.8rem/1.07 Georgia,serif}h2{font-size:1.7rem;margin-top:32px}p{max-width:85ch}h3{font-size:1rem;margin:0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}article{background:white;border:1px solid #c7cfca;border-radius:5px;padding:10px}img{display:block;width:100%;min-height:15px}select,input{max-width:100%}input{width:50%}label{display:block;margin:10px 0}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #abbcb5;padding:6px;text-align:left}.scroll{overflow-x:auto}.note,small{color:#485856;font-size:.82rem}.slots{display:grid;grid-template-columns:repeat(11,1fr);gap:2px}.slot{height:37px;display:grid;align-items:end;position:relative;border-bottom:4px solid transparent}.slot.on{border-bottom-color:#eb952d}.bar{width:100%;background:#27766b}.method{padding:15px;border-left:3px solid #28746b;background:#e4eeea}.timeline{font-variant-numeric:tabular-nums}a{color:#0e655e}
</style><h1>Which earlier observations should an action model revise?</h1>
<p class=method>The same trained robot sees twelve past and current observations. A new image can change how its transformer interprets an earlier one. This experiment replaces only those earlier memory vectors given to its action decoder. Every condition retains the same current vector on shared inputs and issues a new 20-command proposal every ten controls.</p>
<h2>Four readouts on two physical starts</h2><p>Move the slider to compare the real exterior camera. Below each frame, eleven bars show the ordinary decoder’s attention from oldest to most recent historical slot. Orange marks the slots the deployed readout revised. Point at a slot for its attention and the change in its representation. Left-padded positions at the beginning repeat the first observation. For a prefix reading, the transformer recomputes each historical slot using only earlier positions in this particular twelve-slot window. The crop and slot positions advance at each plan request. Each display holds the last recorded image and planning decision through the selected control.</p>"""
    body+=f'<label>Instruction <select id="scene">{opts}</select></label><label>Control <input id="tick" type="range" min=0 step=1 value=0> <span id="status" class="timeline"></span></label><p id="cohort"></p><main>'+''.join(grids)+'</main>'
    body+="""<h2>Paired physical completions</h2><p>Eight instruction identities were excluded from the earlier revision diagnostic. Six are familiar to the underlying motor and two come from LIBERO-10. Two physical starts per instruction and three trained motors give 48 seeded executions per mode. Intervals resample whole instructions. In the excluded column only two distinct tasks contribute.</p><div class=scroll><table><thead><tr><th rowspan=2>Comparison</th><th colspan=3>Familiar · 12 physical starts</th><th colspan=3>Excluded · 4 physical starts</th></tr><tr><th>Solved</th><th>Unique wins / losses</th><th>Δ pp [95%]</th><th>Solved</th><th>Unique wins / losses</th><th>Δ pp [95%]</th></tr></thead><tbody>"""
    body+=''.join(components)+'</tbody></table></div>'
    p=padding['full_vs_prefix'];s=padding['attention_vs_donor']
    body+=(f"<h2>When did commands first diverge?</h2><p>Full and prefix readouts issued different "
           f"first commands on {p['tick_zero']}/{p['pairs']} pairs. A total of {p['before_tick20']}/{p['pairs']} "
           f"diverged before tick 20, the first plan query with twelve distinct observed timestamps. "
           f"The attention and source-donor readouts diverged at tick zero in {s['tick_zero']}/{s['pairs']} "
           "pairs. All twelve slots contain the same measurement at reset, with distinct positional "
           "embeddings. The success comparison therefore includes effects of how the transformer "
           "initializes its padded history.</p>")
    (root/'padding_diagnostic.json').write_text(json.dumps(padding,indent=2))
    body+=f"<p>All {study['unique_physical_starts']} starts matched across modes and seeds. Across {study['total_common_launches']} pairwise common-input launches, the normal current memory and the ordinary full proposal matched exactly. Each launch can enter several pairwise comparisons. The source donor uses recorded demonstration positions at 10 Hz. Native controls run at 20 Hz.</p>"
    body+='<p><a href="../protocol.json">Registered protocol</a> · <a href="../scores.json">Per-task outcomes and paired prefix checks</a> · <a href="../verified.json">Verification</a></p>'
    payload=json.dumps(plots,separators=(',',':')).replace('</','<\\/')
    body+='<script>const study='+payload+';</script>'
    body+="""<script>
const el=k=>document.getElementById(k),scene=el('scene'),tick=el('tick');
function draw(){const x=study[+scene.value],t=+tick.value;el('status').textContent=t;el('cohort').textContent='Suite '+x.suite+' · task '+x.task+' · initial state '+x.init+' · motor seed '+x.seed;
for(const [mode,clip] of Object.entries(x.clips)){const card=el(mode),i=Math.max(0,clip.ticks.findLastIndex(k=>k<=t)),j=Math.max(0,clip.launches.findLastIndex(k=>k<=t));card.querySelector('img').src=clip.images[i];card.querySelector('.note').textContent='Camera '+clip.ticks[i]+' · plan '+clip.launches[j]+' · '+(clip.success?'goal reached':'goal incomplete');
const tray=card.querySelector('.slots');tray.replaceChildren();const weights=clip.attention[j],m=Math.max(...weights,.001);
weights.forEach((v,k)=>{const a=document.createElement('span'),bar=document.createElement('i');a.className='slot'+(clip.selected[j][k]?' on':'');bar.className='bar';bar.style.height=(2+26*v/m)+'px';a.title='Historical slot '+(k+1)+' of 11 · attention '+v.toFixed(4)+' · revision RMS '+clip.revisions[j][k].toFixed(4)+' · '+(clip.selected[j][k]?'full-window reading':'current-window prefix');a.append(bar);tray.append(a)});}}
function reset(){tick.max=Math.max(...Object.values(study[+scene.value].clips).map(v=>v.ticks.at(-1)));tick.value=0;draw()}scene.onchange=reset;tick.oninput=draw;reset()
</script></html>"""
    folder=root/'report';folder.mkdir(exist_ok=True);(folder/'index.html').write_text(body)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
