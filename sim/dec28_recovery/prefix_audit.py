"""Check equality of prespecified pre-disturbance states and committed decisions."""
from pathlib import Path
import json,sys
import numpy as np
def audit(root):
    f=root/'labels/test';digests=[];d=[];equal=[]
    for e in sorted(f.glob('g*.json')):digests.append(json.loads(e.read_text())['digest'])
    for p in sorted(f.glob('*_nominal_none.json')):
        other=f/(p.name.replace('_nominal_none','_nominal_approached_mug_shift'))
        orig=json.loads(p.read_text());later=json.loads(other.read_text());assert orig['digest']==later['digest']
        sa=json.loads(p.with_name(p.stem+'_precommit.lock').read_text());sb=json.loads(other.with_name(other.stem+'_precommit.lock').read_text());delta=max(abs(np.array(s['score'])-np.array(sb['predictions'][k]['score'])).max() for k,s in sa['predictions'].items())
        d.append(float(delta));equal.append(sa['online']==sb['online'])
    assert len(d)==40 and all(equal) and max(d)<1e-4
    (root/'prefix_audit.json').write_text(json.dumps(dict(histories=len(digests),distinct_exact_hashes=len(set(digests)),nominal_disturbed_vs_nominal_base_pairs=len(d),maximum_reader_delta=max(d),matched_first_online_choice=sum(equal)),indent=2))
if __name__=='__main__':audit(Path(sys.argv[1]))
