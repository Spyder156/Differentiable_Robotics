"""Layout-resampled paired native placements and resource contrasts for each reader."""
from pathlib import Path
import json,sys
import numpy as np

def compute(root):
    groups=json.loads((root/'placement_results.json').read_text())['groups']
    base=['raw','ema','inertia','prediction','straight','guard_prediction','guard_straight','proprio']
    pairs=[(k+'_signed',k+'_scalar') for k in base]+[(a+'_'+g,b+'_'+g)for a,b in [('guard_straight','guard_prediction'),('straight','prediction'),('guard_straight','raw'),('raw','proprio')]for g in ['signed','scalar']]
    rng=np.random.default_rng(290381);draw=rng.integers(0,10,(10000,10));out=[]
    for group,r in groups.items():
        for a,b in pairs:
            for sd in ['11','22','33','ensemble']:
                for rule in ['utility','median','one_per_pair']:
                    va=np.asarray(r['arms'][a+'_'+sd][rule]['by_layout']);vb=np.asarray(r['arms'][b+'_'+sd][rule]['by_layout'])
                    d=va-vb;n=va[:,2]
                    den=n[draw].sum(1);ok=den>0
                    z=d[draw].sum(1)[ok,:2]/den[ok,None]
                    ci=np.quantile(z,[.025,.975],axis=0).T
                    out.append(dict(condition=group,reader_a=a,reader_b=b,seed=sd,rule=rule,n=int(n.sum()),placement_count_delta=int(d[:,0].sum()),retry_count_delta=int(d[:,1].sum()),placement_ci=ci[0].tolist(),retry_rate_ci=ci[1].tolist()))
    outp=root/'paired_contrasts.json';outp.write_text(json.dumps(dict(unit='native layout, all color and condition requests together',repetitions=len(draw),records=out)))
if __name__=='__main__':compute(Path(sys.argv[1]))
