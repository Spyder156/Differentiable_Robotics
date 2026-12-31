"""Declare task-conditioned motor and charge all candidate inspections before live outcomes."""
from attention_rollout_protocol import NATIVE,HELD,cases,digest,dumps,stable
from pathlib import Path
import json

def register():
    path=NATIVE/'runtime_lock.json';models=NATIVE.parent/'goal_fit';weights={k:digest((models/(k+'.pt')).read_bytes())for k in ('one_11','two_11','shared_11')}
    for k,sha in weights.items():assert json.loads((models/(k+'.json')).read_text())['sha256']==sha
    records=[]
    for n,c in enumerate(cases(HELD,[32])):
        band=n%2;at=8*((2,7)[band]+stable(('candidate',c['id'],band))%4)+4
        for sign in (0,-1,1):records.append(dict(c,id=c['id']+f'_b{band}_{sign:+d}',band=band,physical=c['id'],fork=at,perturb=sign))
    doc=dict(registration=digest((NATIVE/'protocol.json').read_bytes()),parent=weights['two_11'],weights=weights,
        authority='Before the first new refiner native deployment or branch: the primary uses source-fitted explicit-goal attention. Resolve the actually supplied native language through its exact public instruction table. No numeric suite/task index is a motor sensor. The released foundation policy continues to receive the actual language as usual. Original fit/tune task IDs0–5 in three short suites, held IDs6–9 and all long excluded from action targets. All physical future arms use true two-trained seed11 with one cached pass at nominal launches. The original stock historical parity smoke is separate.',
        shared='Add the jointly trained shared model at one and two passes to the full seed11 80-start enrolled roster and prespecified seed22/33 balanced16. Same weights and same inputs within depth comparison.',
        live='Count and actually execute all four arrived sensor inspections per complete40 even once an intervention was spent. Ignore any subsequent triggers until the next block. Three methods therefore share the full camera/mixer as well as real extra call budget.',
        extra=dict(priority='After original test88 and source-locked repeated live264.',cases=records,arms=['carry','extra_pass','refresh'],description='Before fork, 4 true controls apply opposite X offsets to existing action: add +/−0.15 normalized arm-X and clip just that axis to [−1,1], approximately up to30mm requested, measured response reported. Compare same roster under no disturbance. Controllers only observe their actual image/state history and actual preceding commands. Model prices and weights remain frozen; separate exposed sensor+choice lock before any new terminal release.'))
    raw=dumps(doc)
    if path.exists():assert path.read_bytes()==raw
    else:path.write_bytes(raw)
    return doc
if __name__=='__main__':register()
