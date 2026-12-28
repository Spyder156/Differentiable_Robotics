"""Expose the real single-request deployment and uncertainty at the independent layout level."""
from pathlib import Path
import json,sys
import numpy as np
root=Path(sys.argv[1]);p=root/'prospective';read=lambda f:json.loads(f.read_text())
both={'paired_loss':read(p/'results.json'),'standalone':read(root/'standalone/results.json')}
rows=[];effects={};rng=np.random.default_rng(173);boot=rng.integers(0,8,(20000,8))
for condition in ['nominal','wide','offset','all']:
 for training,conditions in both.items():
    d=conditions[condition]
    pref='all4' if training=='paired_loss' else 'standalone';rule_table={}
    for method in ['query_geometry','query_scalar']:
        key=f'{pref}_{method}_full_ensemble';entry=d['arms'][key]
        for rule in ['threshold','paired']:
            r=entry[rule];rows.append(dict(condition=condition,training=training,readout=method,rule=rule,n=d['n'],**r))
    for rule in ['threshold','paired']:
        refs=[d['arms'][f'{pref}_{m}_full_ensemble'][rule] for m in ['query_geometry','query_scalar']]
        delta=(np.array(refs[0]['by_layout'])-refs[1]['by_layout'])/(d['n']/8)
        rule_table[rule]=dict(signed_minus_scalar=float(delta.mean()),layout_ci=np.quantile(delta[boot].mean(1),[.025,.975]).tolist())
    effects[condition+'_'+training]=rule_table
(root/'prospective_summary.json').write_text(json.dumps(dict(rows=rows,paired_differences=effects),indent=2))
headers=['Native scene','Training loss','Readout','Decision rule','Goals','Retries']
header=''.join('<th>'+s+'</th>'for s in headers)
tr=''.join('<tr>'+''.join('<td>'+str(s)+'</td>'for s in [r['condition'],r['training'],r['readout'].replace('query_',''),{'threshold':'Own goal only','paired':'One retry per two goals'}[r['rule']],f"{r['success']} / {r['n']}",r['calls']])+'</tr>' for r in rows if r['condition']!='all')
phys=''.join(f'<li>{c}: {d["fewer_than_1cm_lift"]}/32 physical histories raised neither mug by 1 cm at the decision; {d["neither_mug_placed_if_continued"]}/32 placed neither mug when continued. No-retry, always-retry and best possible exactly-half-retry scores were {d["never"]}, {d["always"]}, {d["oracle_half"]} out of {d["n"]}.</li>' for c,d in both['paired_loss'].items() if c!='all')
html=f'''<!doctype html><meta charset="utf-8"><title>Native terminal credit on eight new layouts</title><style>body{{font:16px/1.55 system-ui;background:#f6f8f4;color:#173b33;max-width:1080px;margin:2em auto;padding:0 1.3em}}table{{border-collapse:collapse;background:#fff}}td,th{{text-align:left;border-bottom:1px solid #cddcd5;padding:.45em .8em}}p{{max-width:82ch}}</style><h1>Can terminal success teach the clock which mug to move?</h1><p>Eight new LIBERO layouts were generated with seeds 97100–97107. Each has four side/color assignments and three physical conditions. The first uses nominal spacing, the second widens the mug separation by 4 cm, and the last offsets the approach by 7.8 cm. Each of the 96 actual prefixes was restored for continuation and both goal-specific reacquisitions.</p><p>The input is a color bit, DINO patch tokens from the external camera, measured robot state and previous applied command. The readout is trained at one natural decision only. Its target is native terminal success after retry minus native terminal success after continuation. The signed readout is the determinant of two normalized consecutive chords in a learned 2D plane. Positive orientation is trained to recommend retry. The matched scalar readout is a tanh of a linear projection of the same-size recurrent state. The self-contained regression uses independently sampled single requests and mean squared error. The paired-loss version adds 0.15 times a within-prefix color ranking loss. Neither uses cross-episode synchronization, future images, contact labels, target heights or a supervised object tracker.</p><p>The own-goal rule retries above the source-validation median score. One-retry-per-two-goals also evaluates the alternate color on the current observation to make exactly one retry per pair. Once a retry is selected, the scripted executor receives the actual target location. These are physical branch-routing results, not a learned reaching controller.</p><ul>{phys}</ul><table><tr>{header}</tr>{tr}</table>'''
(p/'report.html').write_text(html)
