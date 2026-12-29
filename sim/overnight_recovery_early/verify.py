"""Check every matched prefix and camera frame. Release calibrating outcomes or independently locked test outcomes."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from register import sha,put

def verify(root,split,lock=None,lock_sha=None):
    assert split in ('cal','test');base=root/split
    if split=='test':assert lock and len(lock_sha)==64 and sha(lock)==lock_sha
    src=json.loads((base/'prefix_verified.json').read_text());expected=36 if split=='cal' else 54
    rows=[json.loads(x) for x in (base/'cases.jsonl').read_text().splitlines()]
    assert len(rows)==expected and len(list((base/'branches').glob('*.npz')))==2*expected
    goals={};records=[];drifts=[];all_cmd={}
    for r in rows:
        k=r['id'];c=json.loads((base/'receipts'/(k+'_prefix.json')).read_text());pre=base/'prefix'/(k+'.npz');assert sha(pre)==c['sensor_sha']==src['matched_raw_sensor_sha256'][k]
        files=[base/'branches'/(k+'_'+arm+'.npz') for arm in ('carry','decision')];dig=[sha(p) for p in files]
        for p,h in zip(files,dig):assert json.loads(p.with_suffix('.json').read_text())['sha256']==h
        with np.load(pre) as f,np.load(files[0]) as a,np.load(files[1]) as b,np.load(root/'inputs/recovery/refs'/(r['task_name']+'.npz')) as ref:
            t=int(f['decision']);ix=f['ticks'].astype(int);assert t==r['source_close']-6 and min(ix)>0
            checks=dict(start=c['initial']==str(a['initial'])==str(b['initial']),
                history=all(json.loads(str(z['prefix_hash']))[str(t)]==c['prefix_hash'][str(t)] for z in (a,b)),
                controls=np.array_equal(a['actions'][:t],b['actions'][:t]),
                source_commands=np.array_equal(a['actions'][:t],ref['action'][:t]) and hashlib.sha256(np.ascontiguousarray(ref['action'][:t]).tobytes()).hexdigest()==c['source_action_hash'],
                physics=all(np.array_equal(a[x][:t+1],b[x][:t+1]) for x in ('q','truth_positions','truth_touch','truth_grasp','truth_clauses')),
                proprio=all(np.array_equal(z['q'][ix],f['q']) and np.array_equal(z['actions'][ix-1],f['prev']) for z in (a,b)))
            fa=a['frames']<=t;fb=b['frames']<=t;checks['films']=all(np.array_equal(a[x][fa],b[x][fb]) for x in ('frames','rgb','wrist'))
            matching=[(i,int(u)-ix[0]) for i,u in enumerate(a['frames']) if ix[0]<=u<=t]
            checks['observed_cameras']=bool(matching) and all(np.array_equal(z[x][i],f[x][j,::2,::2]) for z in (a,b) for x in ('rgb','wrist') for i,j in matching)
            if not all(checks.values()):drifts.append(dict(id=k,checks=checks))
            goals[k]=dict(carry=int(a['goal']),decision=int(b['goal']))
            obj=int(a['truth_target']);had_contact=bool(a['truth_touch'][:t+1,obj].any());had_grasp=bool(a['truth_grasp'][:t+1,obj].any())
            records.append(dict(id=k,group=r['group'],decision=t,source_close=r['source_close'],common_control_count=t,carry_sha=dig[0],decision_sha=dig[1],reset=c['initial'],
                                observed_target_contact_before_decision=had_contact,observed_bilateral_before_decision=had_grasp,carry_steps=len(a['actions']),retry_steps=len(b['actions']),checks=checks))
    out=root/('calibration_goals.json' if split=='cal' else 'native_goals.json');put(out,goals)
    receipt=dict(cases=len(rows),native_futures=len(records)*2,commands=sum(v['carry_steps']+v['retry_steps'] for v in records),exact_pairs=len(records)-len(drifts),mismatches=drifts,
                 source_close_offset=-6,any_true_prior_target_contact=sum(v['observed_target_contact_before_decision'] for v in records),any_true_prior_bilateral=sum(v['observed_bilateral_before_decision'] for v in records),goal_sha256=sha(out),choice_lock_sha=lock_sha,records=records)
    put(base/'pair_release.json',receipt);put(base/'verified.json',{k:v for k,v in receipt.items() if k!='records'}|{'pair_release':sha(base/'pair_release.json')})
    return receipt

if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None,sys.argv[4] if len(sys.argv)>4 else None)
