"""Does smoothing the camera actually smooth the physical hand? Fixed-duration, paired audit."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation')
OUT=ROOT/'continuity_motion'
SPEC=dict(primary='Same ACT weights and physical start. Compare raw vs quarter-rate causal visual EMA on the measured Cartesian hand path during the first 40 controls. Whole physical traces already exist; secondary analysis selected before computing these statistics.',
    metrics='RMS ||third finite difference of hand XYZ|| in mm per control cubed. Also RMS speed (mm/control), RMS second difference, dimensionless third-difference/speed, full-path length and delivered visual turn. These describe high-frequency articulation, not intent or the safety of a trajectory. For the uninterrupted pre-contact window use the first up to 40 controls before either trace touches the scene. No time warping.',
    comparison='Within raw-trained and smooth-trained motors separately. 36 task/init/fit triples on 12 instructions. Pair within triple; bootstrap instructions (12), averaging their cases and both fit seeds under the registered sample sizes. Positive means more under EMA. Compare end-to-end task results from registered main study independently.')
def metrics(z,n):
    q=z['q'][:n,:3].astype(float)*1000
    dv=np.diff(q,axis=0);acc=np.diff(dv,axis=0);j=np.diff(acc,axis=0)
    rms=lambda v:float(np.sqrt(np.sum(v*v,axis=1).mean()))
    vel=rms(dv);jerk=rms(j)
    return dict(speed=vel,acceleration=rms(acc),jerk=jerk,relative_jerk=jerk/max(vel,1e-8),
        length_mm=np.linalg.norm(dv,axis=1).sum(),visual_turn=float(np.nanmean(z['turn'][2:n])))


def score():
    dest=ROOT/'continuity_control'
    design=json.loads((dest/'design.json').read_text())
    records=[];stats={}
    for motor in ('raw','smooth'):
        for c in design['cases']:
            stem=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}_s{c['seed']}_{motor}_"
            with np.load(dest/'native'/(stem+'raw.npz')) as raw,np.load(dest/'native'/(stem+'ema.npz')) as ema:
                assert np.array_equal(raw['start'],ema['start'])
                n=min(40,len(raw['q']),len(ema['q']))
                times=[int(z['touch_at']) for z in (raw,ema) if int(z['touch_at'])>=0]
                for window,end in [('first40',n),('before_either_touch',min([n]+times))]:
                    if end<4:continue
                    for style,z in [('raw',raw),('ema',ema)]:
                        records.append(dict(motor=motor,window=window,case=stem,task=f"{c['suite']}_{c['task']}",style=style,controls=end,success=int(z['success']),**metrics(z,end)))
        for window in ['first40','before_either_touch']:
            sub=[r for r in records if r['motor']==motor and r['window']==window]
            raw=[r for r in sub if r['style']=='raw'];ema=[r for r in sub if r['style']=='ema']
            assert [r['case'] for r in raw]==[r['case'] for r in ema]
            tasks=np.array([r['task'] for r in raw]);ids=np.unique(tasks)
            draws=np.random.default_rng(61703).integers(len(ids),size=(12000,len(ids)))
            out=dict(case_pairs=len(raw),native_tasks=len(ids),min_controls=min(r['controls'] for r in raw),metrics={})
            for key in ['speed','acceleration','jerk','relative_jerk','length_mm','visual_turn','success']:
                a=np.array([r[key] for r in raw]);b=np.array([r[key] for r in ema]);d=b-a
                td=np.array([d[tasks==i].mean() for i in ids])
                out['metrics'][key]=dict(raw=float(a.mean()),ema=float(b.mean()),paired=float(d.mean()),ci95=np.quantile(td[draws].mean(1),[.025,.975]).tolist())
            stats[motor+'_'+window]=out
    with (OUT/'paired_traces.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (OUT/'results.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    import sys
    if 'register' in sys.argv:(OUT/'protocol.json').write_text(json.dumps(SPEC,indent=2))
    else:score()
