"""Independently recover the early/late/carry payoff table after source or prospective authorization."""
import sys,json
from pathlib import Path
import numpy as np
from register import sha,put
def verify(r,split,lock=None,signed=None):
    if split=='test':assert lock and sha(lock)==signed and len(signed)==64
    b=r/split;rows=[json.loads(s) for s in (b/'cases.jsonl').read_text().splitlines()];n=24 if split=='cal' else 36
    assert len(rows)==n and len(list((b/'branches').glob('*.npz')))==3*n
    pre=json.loads((b/'prefix_verified.json').read_text());records=[];bad=[];goals={}
    for row in rows:
        k=row['id'];m=json.loads((b/'receipts'/(k+'.json')).read_text());paths={a:b/'branches'/(k+'_'+a+'.npz') for a in ('carry','early_retry','late_retry')}
        hashes={a:sha(p) for a,p in paths.items()}
        assert all(json.loads(p.with_suffix('.json').read_text())['sha']==hashes[a] for a,p in paths.items())
        with np.load(paths['carry']) as carry,np.load(paths['early_retry']) as early,np.load(paths['late_retry']) as late:
            ok={'reset':all(str(v['initial'])==m['initial'] for v in (carry,early,late))};a_ges={}
            for stage,branch in [('early',early),('late',late)]:
                p=b/stage/(k+'.npz');assert sha(p)==pre['sha256'][k][stage];v=m['phases'][stage];t=v['last'];a_ges[stage]=t
                with np.load(p) as f:
                    ix=f['ticks'].astype(int)
                    ok[stage+'_actions']=np.array_equal(carry['actions'][:t],branch['actions'][:t])
                    ok[stage+'_physics']=all(np.array_equal(carry[field][:t+1],branch[field][:t+1]) for field in ('q','truth_positions','truth_grasp','truth_touch','truth_clauses'))
                    ok[stage+'_hash']=not v['eligible'] or all(json.loads(str(z['prefix_hash']))[str(t)]==m['expected'][str(t)] for z in (carry,branch))
                    ok[stage+'_observed_state']=all(np.array_equal(z['q'][ix],f['q']) and np.array_equal(z['actions'][ix-1],f['prev']) for z in (carry,branch))
                    ia=carry['frames']<=t;ib=branch['frames']<=t;ok[stage+'_films']=all(np.array_equal(carry[v][ia],branch[v][ib]) for v in ('frames','rgb','wrist'))
                    ids=[(j,int(w)-ix[0]) for j,w in enumerate(carry['frames']) if ix[0]<=w<=t];ok[stage+'_sensor_images']=bool(ids) and all(np.array_equal(z[field][j],f[field][l,::2,::2]) for z in (carry,branch) for field in ('rgb','wrist') for j,l in ids)
            if not all(ok.values()):bad.append(dict(id=k,checks=ok))
            goals[k]={'carry':int(carry['goal']),'early_retry':int(early['goal']),'late_retry':int(late['goal'])}
            records.append(dict(id=k,reset=m['initial'],early_decision=a_ges['early'],late_decision=a_ges['late'],hashes=hashes,exposure={key:v['eligible'] for key,v in m['phases'].items()},
                                steps={'carry':len(carry['actions']),'early_retry':len(early['actions']),'late_retry':len(late['actions'])},checks=ok))
    name='calibration_goals.json' if split=='cal' else 'native_goals.json';put(r/name,goals);existing=json.loads((r.parent/'recovery_timing'/name).read_text());assert not set(existing)&set(goals)
    put(r/('union_calibration_goals.json' if split=='cal' else 'union_goals.json'),existing|goals)
    proof=dict(cases=n,physical_futures=3*n,exact_triples=n-len(bad),mismatches=bad,applied_commands=sum(sum(v['steps'].values()) for v in records),
            early_sibling_sensor_exact=pre['exact_clean_siblings'],goals=sha(r/name),signed=signed,protocol=sha(r/'protocol.json'),records=records)
    put(b/'pair_release.json',proof);put(b/'verified.json',{k:v for k,v in proof.items() if k!='records'}|{'full_verification':sha(b/'pair_release.json')})
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None,sys.argv[4] if len(sys.argv)>4 else None)
