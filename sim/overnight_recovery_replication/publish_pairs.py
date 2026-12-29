"""Release all prospective terminal pairs together, only after exact reset/prefix checks."""
import json,sys
from pathlib import Path
import numpy as np
from score import dump,sha

def publish(root):
    cases=[json.loads(t) for t in (root/'cases.jsonl').read_text().splitlines()]
    lock=json.loads((root/'choice_lock.json').read_text());assert lock['physical_future_rows_at_lock']==0 and sha(root/'choices.json')==lock['choices']
    assert len(cases)==90 and len(list((root/'branches').glob('*.npz')))==180
    goals={};records=[];steps=0
    for row in cases:
        key=row['id'];pre=root/'prefix'/(key+'.npz');ac=root/'branches'/(key+'_carry.npz');ar=root/'branches'/(key+'_decision.npz')
        with np.load(pre) as p,np.load(ac) as a,np.load(ar) as b:
            t=int(p['decision']);assert str(p['initial'])==str(a['initial'])==str(b['initial'])
            assert all(json.loads(str(z['prefix_hash']))[str(t)]==json.loads(str(p['prefix_hash']))[str(t)] for z in (a,b))
            assert len(a['actions'])>=t and len(b['actions'])>=t
            assert all(np.array_equal(a[k][:end],b[k][:end]) for k,end in [('actions',t),('q',t+1),('truth_positions',t+1),('truth_grasp',t+1),('truth_touch',t+1),('truth_clauses',t+1)])
            af=a['frames']<=t;bf=b['frames']<=t
            assert all(np.array_equal(a[k][af],b[k][bf]) for k in ('frames','rgb','wrist'))
            goals[key]=dict(carry=int(a['goal']),decision=int(b['goal']));records.append(dict(id=key,reset=str(p['initial']),common_control_count=t,carry_sha=sha(ac),decision_sha=sha(ar)));steps+=len(a['actions'])+len(b['actions'])
    dump(root/'native_goals.json',goals);dump(root/'pair_release.json',dict(native_goals=sha(root/'native_goals.json'),policy_choices=lock['choices'],cases=len(cases),applied_commands=steps,checked=records))
    print(sha(root/'native_goals.json'),steps)
if __name__=='__main__':publish(Path(sys.argv[1]))
