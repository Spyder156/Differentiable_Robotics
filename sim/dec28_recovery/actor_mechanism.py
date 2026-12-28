"""Paired visibility/goal dependence under exact common physical initial states."""
from pathlib import Path
import json,sys
import numpy as np
def compute(root):
    folder=root/'validation_v2';names=['affine','neural','direct','stale','relative','relative_stale'];rows=[]
    for p in sorted((folder/'relative').glob('g*.json')):
        recs={n:json.loads((folder/n/p.name).read_text())for n in names};assert len({r['digest']for r in recs.values()})==1
        for g in [0,1]:
            meta=recs['relative'];contact=meta['initial']['contact'];o={}
            for n,r in recs.items():
                b={v['chosen']:v for v in r['branches']}
                o[n]=int(b[g]['success'][g]);o[n+'_opposite_goal']=int(b[1-g]['success'][g])
            rows.append(dict(id=p.stem,group=meta['group'],goal=g,condition=meta['condition']+'/'+meta['disturbance'],affected=(r['disturbance']=='plate_shift' or (r['disturbance']=='approached_mug_shift' and r['initial']['approach_color']==g and any(v['events'] for v in recs['relative']['branches']))),initial='correct' if contact[g] else 'wrong' if contact[1-g] else 'empty',outcomes=o))
    assert len(rows)==64
    cats={'all':rows}
    for key in ['goal','condition','initial','affected']:
        for v in sorted({r[key] for r in rows}):cats[str(key)+'_'+str(v)]=[r for r in rows if r[key]==v]
    res={k:dict(n=len(a),success={n:sum(r['outcomes'][n]for r in a)for n in a[0]['outcomes']})for k,a in cats.items()}
    (root/'actor_mechanism.json').write_text(json.dumps(dict(groups=res,paired=rows),indent=2))
if __name__=='__main__':compute(Path(sys.argv[1]))
