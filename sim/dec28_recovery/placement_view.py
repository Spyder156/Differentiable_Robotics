"""A self-contained viewer for initial camera histories, learned turns, and physical forks."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
from make_view import photo

def build(root):
    folder=root/'labels/test';scores=json.loads((root/'placement_results.json').read_text())['groups'];all_rows=scores['all']
    trials=[]
    for p in sorted(folder.glob('g*.json')):
        r=json.loads(p.read_text());s=json.loads(p.with_name(p.stem+'_precommit.lock').read_text())
        arms={b['chosen']:b for b in r['branches']}
        for goal in (0,1):
            contact=r['initial']['contact'];tag='target contact' if contact[goal] else 'other contact' if contact[1-goal] else 'empty'
            y=[int(arms[c]['success'][goal])for c in (-1,goal)]
            trials.append(dict(id=p.stem,goal=goal,condition=r['condition']+' / '+r['disturbance'],tag=tag,y=y,scores=s['predictions'],arms=arms))
    # Include the first occurrence of every measured-contact x terminal-payoff pattern,
    # plus the first post-plan moving-object examples for each goal.
    seen=set();items=[]
    for r in trials:
        key=(r['tag'],*r['y']);case=r['condition']
        keep=key not in seen
        if 'shift' in case:
            dynamic=(case,r['goal'],*r['y']);keep|=dynamic not in seen;seen.add(dynamic)
        seen.add(key)
        if not keep:continue
        d=r['id'];g=r['goal'];goals={}
        with np.load(folder/(d+'_prefix.npz'))as f:
            hist=[photo(im)for im in f['rgb'][1::2]];grip=f['prev_action'][1::2,-1].tolist();q=f['proprio'][1::2];ap=np.round(np.abs(q[:,-1]-q[:,-2])*1000,1).tolist()
        for c in [-1,g]:
            with np.load(folder/(d+f'_b{c+1}.npz'))as f:goals[str(c)]=dict(rgb=[photo(im)for im in f['rgb']],ticks=f['ticks'].tolist(),events=r['arms'][c]['events'],success=r['arms'][c]['success'][g])
        keys=['raw','guard_prediction','guard_straight']
        trace={};preds=r['scores']
        for k in keys:
            signed=preds[k+'_signed_11'];direct=preds[k+'_scalar_11']
            trace[k]=dict(plane=signed['plane'],trajectory=signed['trajectory'],direct=direct['trajectory'],selected=[signed['utility'][g],direct['utility'][g]])
        items.append(dict(id=d,color=g,condition=case,contact=r['tag'],history=hist,grip=grip,aperture=ap,arms=goals,trace=trace))
    rows=[]
    for mode in ['proprio','raw','ema','inertia','prediction','straight','guard_prediction','guard_straight']:
        cols=[]
        for kind in ['signed','scalar']:
            arm=all_rows['arms'][mode+'_'+kind+'_ensemble']['utility'];cols.extend([str(arm['success']),str(arm['calls'])])
        rows.append('<tr><th>'+mode+'</th>'+''.join('<td>'+x+'</td>' for x in cols)+'</tr>')
    html=(Path(__file__).with_name('placement_template.html').read_text().replace('{{TABLE}}',''.join(rows)).replace('{{DATA}}',json.dumps(items,separators=(',',':'))).replace('{{N}}',str(all_rows['n'])).replace('{{CONTINUE}}',str(all_rows['always_continue'])).replace('{{RETRY}}',str(all_rows['always_retry'])))
    (root/'placement_view.html').write_text(html)

if __name__=='__main__':build(Path(sys.argv[1]))
