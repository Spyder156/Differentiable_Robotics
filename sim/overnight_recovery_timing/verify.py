"""Reconstruct the true three-way utility table from verified early paths and one new late retry."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from register import put,sha
def verify(root,split,lock=None,lock_sha=None):
    if split=='test':assert lock and len(lock_sha)==64 and sha(lock)==lock_sha
    part=root/split;early=root.parent/'recovery_early';ep=early/split;split_count=36 if split=='cal' else 54
    rows=[json.loads(v) for v in (part/'cases.jsonl').read_text().splitlines()];assert len(rows)==split_count
    old_release=json.loads((ep/'pair_release.json').read_text());old={v['id']:v for v in old_release['records']}
    assert len(old)==split_count and len(list((part/'branches').glob('*.npz')))==split_count
    result={};details=[];bad=[]
    for r in rows:
        k=r['id'];p=part/'prefix'/(k+'.npz');rec=json.loads((part/'receipts'/(k+'_prefix.json')).read_text());src=part/'branches'/(k+'_late_retry.npz')
        assert sha(p)==rec['sensor_sha'] and sha(src)==json.loads(src.with_suffix('.json').read_text())['sha256']
        carry=ep/'branches'/(k+'_carry.npz');retry=ep/'branches'/(k+'_decision.npz')
        assert sha(carry)==old[k]['carry_sha'] and sha(retry)==old[k]['decision_sha']
        with np.load(p) as f,np.load(carry) as a,np.load(src) as b,np.load(retry) as e:
            t=int(r['late_decision']);i=int(rec['last_observed']);ix=f['ticks'].astype(int)
            assert int(f['decision'])==t and t>r['early_decision'] and i<=t
            checks=dict(same_reset=rec['initial']==str(a['initial'])==str(b['initial'])==str(e['initial']),
                source_hash=not rec['eligible'] or json.loads(str(b['prefix_hash']))[str(t)]==rec['prefix_hash'][str(t)],
                common_actual_commands=np.array_equal(a['actions'][:i],b['actions'][:i]),
                common_physics=all(np.array_equal(a[x][:i+1],b[x][:i+1]) for x in ('q','truth_positions','truth_touch','truth_grasp','truth_clauses')),
                observed_inputs=all(np.array_equal(z['q'][ix],f['q']) and np.array_equal(z['actions'][ix-1],f['prev']) for z in (a,b)))
            fa=a['frames']<=i;fb=b['frames']<=i
            checks['sampled_cameras']=all(np.array_equal(a[x][fa],b[x][fb]) for x in ('frames','rgb','wrist'))
            pairs=[(j,int(u)-ix[0]) for j,u in enumerate(a['frames']) if ix[0]<=u<=i]
            checks['released_cameras_against_prior_carry']=bool(pairs) and all(np.array_equal(z[x][j],f[x][v,::2,::2]) for z in (a,b) for x in ('rgb','wrist') for j,v in pairs)
            if not all(checks.values()):bad.append(dict(id=k,checks=checks))
            result[k]={'early_retry':int(e['goal']),'late_retry':int(b['goal']),'carry':int(a['goal'])}
            details.append(dict(id=k,eligible=rec['eligible'],common_control_count=i,early_decision=r['early_decision'],late_decision=t,reset=rec['initial'],late_sha=sha(src),early_sha=old[k]['decision_sha'],carry_sha=old[k]['carry_sha'],late_steps=len(b['actions']),early_steps=len(e['actions']),carry_steps=len(a['actions']),checks=checks))
    path=root/('calibration_goals.json' if split=='cal' else 'native_goals.json');put(path,result)
    proof=dict(cases=len(rows),early_reused_futures=2*split_count,new_late_futures=split_count,total_true_futures=3*split_count,all_late_opportunities_reached=sum(r['eligible'] for r in details),exact_three_way=split_count-len(bad),mismatches=bad,
               new_late_applied_controls=sum(r['late_steps'] for r in details),previous_controls_reused=sum(r['early_steps']+r['carry_steps'] for r in details),common_before_late=sum(r['common_control_count'] for r in details),
               choices=lock_sha,goals=sha(path),old_early_receipt=sha(ep/'pair_release.json'),records=details)
    put(part/'pair_release.json',proof);put(part/'verified.json',{k:v for k,v in proof.items() if k!='records'}|{'full_verification':sha(part/'pair_release.json')})
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None,sys.argv[4] if len(sys.argv)>4 else None)
