"""Locate physical failure stages on eligible exact replays of the original worlds."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from score import sha
def main(root):
    main=json.loads((root/'scores.json').read_text());lookup={(r['seed'],r['suite'],r['task'],r['init']):r for r in main['rows']}
    dest=root/'stages';cases={};digest={}
    repeat=json.loads((root/'pilot_repeats.json').read_text())
    for f in dest.glob('*/*.npz'):
        with np.load(f) as z:r=json.loads(str(z['summary']))
        previous=repeat.get('native/'+str(f.relative_to(dest)))
        if previous:
            r['pilot_repeats']=previous
            r['strict']=r['strict'] and all(previous['first'][k] for k in ('initial','states','images','duration','goal'))
        k=(r['seed'],r['suite'],r['task'],r['init']);assert int(r['native_success'])==lookup[k]['arms'][r['arm']]['success']
        cases.setdefault(k,{})[r['arm']]=r;digest[str(f.relative_to(dest))]=sha(f)
    assert len(cases)==240 and len(digest)==720 and all(len(a)==3 for a in cases.values())
    def stage(r):
        for key,name in [('target_lift','after_held_lift'),('target_grasp','grasp_without_measured_lift'),('target_contact','finger_contact_without_bilateral_grasp')]:
            if r[key]>=0:return name
        return 'no_named_target_contact'
    panels={}
    for level in ('strict','kinematic'):
        panels[level]={}
        for split in ('familiar','excluded'):
            panel=[v for k,v in cases.items() if (k[1]=='10')==(split=='excluded')]
            outcomes={}
            for variant in ('residual','sensory'):
                eligible=[(v['stock'],v[variant]) for v in panel if v['stock'][level] and v[variant][level] and v['stock']['named'] and v[variant]['named']]
                counters={}
                for actor,pos in [('stock',0),(variant,1)]:
                    rr=[p[pos] for p in eligible];counters[actor]={key:sum(r[key]>=0 for r in rr) for key in ('target_contact','target_grasp','target_lift')}
                    counters[actor]['goals']=sum(r['native_success'] for r in rr)
                gains=[p for p in eligible if p[1]['native_success']>p[0]['native_success']];losses=[p for p in eligible if p[0]['native_success']>p[1]['native_success']]
                outcomes[variant]=dict(enrolled=len(panel),strict_pair=sum(v['stock'][level] and v[variant][level] for v in panel),named_pair=len(eligible),stages=counters,
                                      gains_losing_stock_stage=dict(Counter(stage(p[0]) for p in gains)),
                                      losses_losing_variant_stage=dict(Counter(stage(p[1]) for p in losses)))
            panels[level][split]=outcomes
    r=dest/'results.json';r.write_text(json.dumps(dict(panels=panels,digest=digest,scenes=[list(v.values()) for v in cases.values()]),indent=2))
    (dest/'verified.json').write_text(json.dumps(dict(tapes=len(digest),full_strict=sum(r['strict'] for v in cases.values() for r in v.values()),result=sha(r)))+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
