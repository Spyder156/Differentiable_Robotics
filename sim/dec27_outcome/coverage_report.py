"""Paired effects and a readable record of the failure-coverage correction."""
from pathlib import Path
import sys,json
import numpy as np
root=Path(sys.argv[1]);r=root/'coverage'
d=json.loads((r/'results.json').read_text());thr=json.loads((r/'source_thresholds.json').read_text());effects={}
rng=np.random.default_rng(912);sample=rng.integers(0,8,(20000,8))
for cohort,cond in d.items():
    effects[cohort]={}
    for c,result in cond.items():
        table=result['arms'];effects[cohort][c]={}
        for m in ['geometry','scalar']:
            for rule in ['median','price_calibrated','fixed_price','paired']:
                first=table[f'expanded_query_{m}_ensemble'][rule];second=table[f'resampled_query_{m}_ensemble'][rule]
                diff=(np.array(first['by_layout'])-np.array(second['by_layout']))/(result['n']/8)
                u=diff[:,0]-.25*diff[:,1]
                effects[cohort][c][m+'_'+rule]=dict(success_difference=float(diff[:,0].mean()),layout_95=np.quantile(diff[:,0][sample].mean(1),[.025,.975]).tolist(),utility_difference=float(u.mean()),utility_layout_95=np.quantile(u[sample].mean(1),[.025,.975]).tolist(),extra_calls=first['calls']-second['calls'])
(r/'paired_effects.json').write_text(json.dumps(effects,indent=2))
rows=[]
for c,o in d['new'].items():
 for m in ['geometry','scalar']:
    for variant in ['resampled','expanded']:
        k=f'{variant}_query_{m}_ensemble';v=o['arms'][k];row=[c,variant,m,o['n']]
        for rule in ['median','price_calibrated','fixed_price']:
            a=v[rule];row.append(f'{a["success"]} / {a["calls"]} / {a["both_retried"]}')
        rows.append('<tr>'+''.join('<td>'+str(val)+'</td>'for val in row)+'</tr>')
html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Do measured failures teach when to retry?</title><style>body{font:16px/1.5 system-ui;max-width:1100px;padding:2em 1em;margin:auto;color:#193d34;background:#f7f9f5}p{max-width:81ch}table{border-collapse:collapse}th,td{padding:.5em;border-bottom:1px solid #cad6cf;text-align:left}th{background:#e1eae1}.overflow{overflow:auto}</style><h1>Do measured failures teach when to retry?</h1><p>We trained signed and scalar readers to predict the difference in actual terminal goal success between retry and continuation. Every decision observes only one instruction. Source coverage adds 80 examples with continuous position offsets, spanning actual successful lifts and misses. The sample-count control repeats the same 80 original source layouts and color/approach assignments with nominal grasps. Both arms use the same 120 other original histories, model width, 450 updates, 48 independently sampled requests per update, three seeds and augmented validation data.</p><p>After the model freeze we generated eight entirely new native base states. Each has four crossed approach and color assignments under three conditions. The y direction and 45-degree diagonal were both absent from source perturbations. The diagonal magnitude (10 cm) also exceeds the 8.5 cm training maximum. For each physical start the simulator restored the same state and ran continuation and both target-specific retries. The retry executor receives the simulator goal position.</p><h2>Independent decisions on the eight new layouts</h2><p>Each cell gives goals reached / retry calls / physical histories where both opposite-goal requests independently triggered a retry. The median threshold targets 50% calls on source validation. The utility calibrator maximizes achieved validation success minus 0.25 per retry. The last column uses an unadjusted score threshold of 0.25. Successful placements can increase when a policy spends more retries. Per-layout effects and resource-matched bounds accompany the raw counts.</p><div class="overflow"><table><tr><th>Perturbation</th><th>Source exposure</th><th>Readout</th><th>Requests</th><th>Median threshold</th><th>Calibrated utility</th><th>Fixed price</th></tr>'''+''.join(rows)+'''</table></div><p><a href="results.json">Full endpoint records and same-budget oracle</a> · <a href="paired_effects.json">Paired layout uncertainty</a> · <a href="source_thresholds.json">Source thresholds</a></p>'''
(r/'report.html').write_text(html)
