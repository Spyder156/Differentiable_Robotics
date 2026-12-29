"""Open blinded native records only after the caller supplies the independently signed choice SHA."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from register import dump,sha

def run(root,lock,expected_lock):
    assert len(expected_lock)==64 and sha(lock)==expected_lock and (root/'prefix_verified.json').is_file()
    rows=[json.loads(v) for v in (root/'cases.jsonl').read_text().splitlines()]
    assert len(rows)==45 and len(list((root/'branches').glob('*.npz')))==90
    records=[];goals={};drifts=[]
    for row in rows:
        key=row['id'];pre=root/'prefix'/(key+'.npz');pr=json.loads((root/'receipts'/(key+'_prefix.json')).read_text());assert sha(pre)==pr['sensor_sha']
        files={a:root/'branches'/(key+'_'+a+'.npz') for a in ('carry','decision')};dig={}
        for arm,p in files.items():
            receipt=json.loads(p.with_suffix('.json').read_text());dig[arm]=sha(p);assert receipt['sha256']==dig[arm]
        with np.load(pre) as p,np.load(files['carry']) as a,np.load(files['decision']) as b:
            t=int(p['decision']);ix=p['ticks'].astype(int);initial=str(p['initial'])
            assert np.array_equal(ix,np.arange(t-19,t+1))
            checks=dict(initial=initial==str(a['initial'])==str(b['initial']),
                prefix_hash=all(json.loads(str(z['prefix_hash']))[str(t)]==pr['prefix_hash'][str(t)] for z in (a,b)),
                physical_prefix=all(np.array_equal(a[k][:t+1],b[k][:t+1]) for k in ('q','truth_positions','truth_grasp','truth_touch','truth_clauses')),
                commands=np.array_equal(a['actions'][:t],b['actions'][:t]),
                observed_pose=all(np.array_equal(p['q'],z['q'][ix]) for z in (a,b)),
                observed_prior_command=all(np.array_equal(p['prev'],z['actions'][ix-1]) for z in (a,b)))
            fa=a['frames']<=t;fb=b['frames']<=t
            checks['rendered_prefix']=all(np.array_equal(a[k][fa],b[k][fb]) for k in ('rgb','wrist','frames'))
            matches=[(j,int(v)-int(ix[0])) for j,v in enumerate(a['frames']) if ix[0]<=v<=t]
            checks['exposed_sensors']=bool(matches) and all(np.array_equal(z[k][j],p[k][k0,::2,::2]) for z in (a,b) for k in ('rgb','wrist') for j,k0 in matches)
            if not all(checks.values()):drifts.append(dict(case=key,checks=checks))
            result={arm:int(bool(z['goal'])) for arm,z in (('carry',a),('decision',b))};goals[key]=result
            records.append(dict(id=key,reset=initial,common_control_count=t,carry_sha=dig['carry'],decision_sha=dig['decision'],
                                carry_steps=len(a['actions']),decision_steps=len(b['actions']),branch_started=int(b['started']),checks=checks))
    dump(root/'native_goals.json',goals)
    receipt=dict(protocol=sha(root/'protocol.json'),choice_lock=expected_lock,choice_filename=lock.name,cases=len(records),native_futures=2*len(records),
                 applied_commands=sum(r['carry_steps']+r['decision_steps'] for r in records),common_prefix_commands=sum(r['common_control_count'] for r in records),
                 exact_native_pairs=len(records)-len(drifts),mismatches=drifts,native_goals=sha(root/'native_goals.json'),checked=records)
    dump(root/'pair_release.json',receipt)
    dump(root/'verified.json',{k:v for k,v in receipt.items() if k!='checked'}|{'pair_release_sha':sha(root/'pair_release.json')})
    print(len(records),len(drifts),receipt['applied_commands'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('choice_lock',type=Path);p.add_argument('lock_sha');x=p.parse_args();run(x.root,x.choice_lock,x.lock_sha)
