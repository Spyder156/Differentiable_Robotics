"""Check when changing the refresh schedule changes what the robot physically does."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def audit(folder):
    receipt=folder/'summary.json'
    study=json.loads(receipt.read_text())
    design=json.loads((folder/'protocol.json').read_text())
    cases=[c for c in design['cases'] if c['split']=='test']
    chosen=study['choices']
    rule_names=['signed','direct']
    if 'lookahead' in chosen:rule_names.append('lookahead')
    def leaf(rule,index):
        v=chosen[rule]
        return (v['leaf'] if isinstance(v,dict) else v)[index]
    records=[]
    error={rule:[] for rule in rule_names}
    hist=Counter()
    exact_replays=0
    for index,c in enumerate(cases):
        src=folder/'test'/(c['key']+'.npz')
        with np.load(src) as f:
            assert f['arms'].tolist()==['EE','EL','LE','LL','fixed8']
            assert f['cuts'].tolist()==[[0,4,16,20],[0,4,16,28],[0,12,16,20],[0,12,16,28],[0,8,16,24]]
            issued=f['commands'];states=f['end_fingerprint'];xyz=f['final_q'][:,:3].astype(float)
            target=f['target_q'][:3].astype(float)
            terminal=np.linalg.norm(xyz-target,axis=1)*1000
            h=f['history']
            assert all(np.array_equal(h[0,0],other[0]) for other in h[1:])
            assert np.array_equal(h[0,1],h[1,1]) and np.array_equal(h[2,1],h[3,1])
            unique=len({tuple(x) for x in issued[:4]})
            hist[unique]+=1
            for a in range(5):
                for b in range(a):
                    if np.array_equal(issued[a],issued[b]):
                        assert states[a]==states[b] and np.array_equal(xyz[a],xyz[b])
            for rule in rule_names:error[rule].append(terminal[leaf(rule,index)])
            a,b=[leaf(rule,index) for rule in ('signed','direct')]
            records.append(dict(key=c['key'],schedule_differs=a!=b,
                 physical_commands_differ=not np.array_equal(issued[a],issued[b]),
                 final_state_differs=states[a]!=states[b],
                 signed_only=bool(terminal[a]<=5<terminal[b]),direct_only=bool(terminal[b]<=5<terminal[a]),
                 hindsight_any_hit=bool(terminal[:4].min()<=5<terminal[:4].max())))
            replay=folder/'verify'/(c['key']+'.npz')
            if replay.exists():
                with np.load(replay) as v:
                    assert v['arms'].tolist()==rule_names
                    for ri,rule in enumerate(rule_names):
                        j=leaf(rule,index)
                        assert np.array_equal(v['commands'][ri],issued[j]) and v['end_fingerprint'][ri]==states[j]
                        assert np.array_equal(v['final_q'][ri],f['final_q'][j])
                        exact_replays+=1
    for rule in rule_names:
        rate=study['rates'][rule]
        official=rate['mm' if 'mm' in rate else 'error_mm']['mean']
        assert np.isclose(official,np.mean(error[rule]),rtol=0,atol=.00005),(rule,official,np.mean(error[rule]))
    assert exact_replays==study['online_exact']
    totals={k:sum(int(r[k]) for r in records) for k in records[0] if k!='key'}
    result=dict(requests=len(records),unique_action_sequences_among_four_schedules=hist,signed_vs_direct=totals,
       exact_online_replays=exact_replays,source_summary=sha256(receipt.read_bytes()).hexdigest(),
       scope='Descriptive analysis of frozen choices, with independent checks of original simulator packets.',records=records)
    dest=folder/'decision_audit.json'
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(result,indent=1));tmp.replace(dest)
    print(folder.name,{k:v for k,v in result.items() if k not in ('records','scope','source_summary')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study_folder',type=Path)
    audit(p.parse_args().study_folder)
