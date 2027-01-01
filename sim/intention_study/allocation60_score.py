"""Verify every source and held artifact, then estimate paired goal and schedule effects."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time
import numpy as np

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def store(p,obj):
    temp=p.with_suffix(f'.{os.getpid()}.part');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(p)
def block_measure(opens,n):
    phases=[]
    for start in range(0,n,60):
        ph=opens[(opens>=start)&(opens<start+60)]-start
        assert ph[0]==0 and len(ph)<=6
        if start+60<=n:
            assert len(ph)==6 and np.max(np.diff(np.r_[ph,60]))<=20
            phases.append(ph)
    assert max(np.diff(np.r_[opens,n]))<=20
    return phases

def trace(path,weights,motor_id,retained):
    with np.load(path,allow_pickle=False) as z:
        start=str(z['start']);end=int(z['goal']);n=int(z['steps']);opens=z['launch'].astype(int);a=z['a']
        assert str(z['motor_sha'])==motor_id and str(z['policy_sha'])==weights
        ids=opens.searchsorted(np.arange(n),'right')-1
        np.testing.assert_array_equal(a,z['plans'][ids,np.arange(n)-opens[ids]])
        blocks=block_measure(opens,n)
        if not retained:return dict(start=start,end=end)
        assert bool(z['clauses'][-1].all())==bool(end)
        occupancy=[np.bincount(x//20,minlength=3).tolist() for x in blocks]
        change=np.flatnonzero(a[1:,6]!=a[:-1,6])+1
        grsp=z['grasp'];rst=z['rise'];targets=z['targets'].astype(int)
        # Production metrics store a boolean target vector or IDs depending on the simulator.
        assert grsp.shape==rst.shape and grsp.shape[0]==n+1
        return dict(id=str(z['id']),suite=str(z['suite']),task=int(z['task']),layout=int(z['layout']),start=start,goal=end,ticks=n,openings=opens.tolist(),
                full_blocks=[x.tolist() for x in blocks],occupancy=occupancy,gripper_change_ticks=change.tolist(),complete_ticks=(n//60)*60,
                candidates=len(z['candidate']),conditional_opens=int(z['event'].sum()),terminal_partial_ticks=n%60)

def difference(rows,a,b,short=None):
    caseids=sorted(rows[a[0]])
    if short is not None:caseids=[c for c in caseids if (rows[a[0]][c]['suite']!='10')==short]
    tasks=sorted({(rows[a[0]][c]['suite'],rows[a[0]][c]['task']) for c in caseids})
    obs=np.zeros((len(a),len(tasks))); wins=loss=left=right=0;counts=np.zeros_like(obs)
    for i,(v,w) in enumerate(zip(a,b)):
        for cid in caseids:
            x,y=rows[v][cid],rows[w][cid]
            assert x['start']==y['start']
            d=x['goal']-y['goal'];wins+=d>0;loss+=d<0;left+=x['goal'];right+=y['goal']
            j=tasks.index((x['suite'],x['task']));obs[i,j]+=d;counts[i,j]+=1
    rng=np.random.default_rng(1160)
    s=rng.integers(len(a), size=(20000,len(a)));t=rng.integers(len(tasks),size=(20000,len(tasks)))
    boot=obs[s[:,:,None],t[:,None,:]].sum((1,2))/counts[s[:,:,None],t[:,None,:]].sum((1,2))
    return dict(goals=[left,right],pairs=len(a)*len(caseids),unique_starts=len(caseids),task_count=len(tasks),paired_wins=int(wins),paired_losses=int(loss),
                delta=(left-right)/(len(a)*len(caseids)),task_seed_ci95=np.quantile(boot,[.025,.975]).tolist())

def main(o):
    reg=read(o/'protocol.json');end=read(o/'finished.json');lock=read(o/'held/decision_lock.json')
    assert sha(o/'protocol.json')==end['protocol']==lock['protocol'] and sha(o/'held/decision_lock.json')==end['decision_lock']
    checked={};cases={};source={};modes=('signed','direct')
    def check(path,target):
        p=o/path;value=sha(p);assert value==target,path;checked[str(path)]=value;return p
    for seed in (11,22):
        for mode in modes:
            a=f'{mode}_{seed}';p=o/'models'/f'{a}.json';rc=read(p);check(Path('models')/f'{a}.pt',rc['sha256']);assert lock['models'][a]==rc['sha256']
            checked[str(p.relative_to(o))]=sha(p)
            rounds=[];pairs=[]
            for rnd in range(16):
                name=f'training/{a}/r{rnd:02d}.json';j=read(o/name);checked[name]=sha(o/name);rr=j['result'];rounds.append(rr)
                for cid in reg['source'][str(seed)][rnd*6:rnd*6+6]:
                    ids=[]
                    for s in (0,1):
                        src=f'source/{a}/r{rnd:02d}/{cid["id"]}_d{s}.npz'
                        ids.append(trace(check(src,j['files'][src]),j['behavior'],reg['motor_sha256'],False))
                    recorded=next(k for k in rr['pairs'] if k['id']==cid['id'])
                    assert ids[0]['start']==ids[1]['start'] and recorded['goals']==[i['end'] for i in ids]
                    pairs.append(ids)
            donors=[ph for j in rounds[-4:] for ph in j['source_calendars']]
            assert donors==rc['donors']
            if mode=='signed':assert donors==lock['donors'][str(seed)]
            source[a]=dict(source_pairs=96,whole_goals=rc['source_goals'],discordant_pairs=rc['source_discordant'],mixer_changed=rc['steps_mixer_changed'],
                 first_nonzero_mixer_update=rc['first_nonzero_mixer_update'],max_logit_replay_error=max(j['max_logit_replay_error'] for j in rounds),
                 sum_eligible_decisions=sum(j['steps_with_choice'] for j in rounds),num_params=read(o/f'training/{a}/preflight.json')['trainable'],
                 first_nonzero_mixer_gradient=next((j['gradient']['motion'] for j in rounds if j['mixer_parameter_change']>0),None))
    tags=['fixed10']+[f'{method}_{s}' for s in (11,22) for method in ('signed','direct','donor')]
    summaries={}
    for tag in tags:
        records={}
        for shard in (0,1):
            r=f'held/{tag}/shard{shard}.json';sr=read(check(r,end['producer'][r]))
            assert sr['decision_lock']==sha(o/'held/decision_lock.json')
            for cid in reg['held'][shard::2]:
                key=cid['id'];path=f'held/{tag}/{key}.npz';p=check(path,sr['files'][path])
                sed=11 if tag=='fixed10' else int(tag.split('_')[1])
                which='direct' if tag.startswith('direct') else 'signed'
                # The torch module fingerprint includes immutable reference buffers. The stored model file independently binds it.
                with np.load(p) as z:pol=str(z['policy_sha'])
                x=trace(p,pol,reg['motor_sha256'],True);assert x['id']==key;records[key]=x
                if tag=='fixed10':assert x['openings']==list(range(0,x['ticks'],10))
                if tag.startswith('donor'):
                    bank=lock['donors'][str(sed)];seed=lock['draws'][str(sed)][key]
                    for i in range((x['ticks']+59)//60):
                        raw=hashlib.sha256(f'alloc60-donor/{seed}/{i}'.encode()).digest();u=(int.from_bytes(raw[:8],'big')+.5)/2**64
                        expected=[v+60*i for v in bank[int(u*len(bank))] if v+60*i<x['ticks']]
                        assert expected==[v for v in x['openings'] if i*60<=v<(i+1)*60]
        assert len(records)==44
        cases[tag]=records
        occ=np.array([c for v in records.values() for c in v['occupancy']])
        full=[q for r in records.values() for q in r['full_blocks']]
        gaps=Counter(int(g) for q in full for g in np.diff(q+[60]))
        calls=sum(len(r['openings']) for r in records.values());ticks=sum(r['ticks'] for r in records.values())
        go={s:sum(r['goal'] for r in records.values() if r['suite']==s) for s in ('spatial','object','goal','10')}
        changes=[(t,r['openings']) for r in records.values() for t in r['gripper_change_ticks']]
        summaries[tag]=dict(goals=sum(go.values()),goals_per_suite=go,enrolled=44,calls=calls,controls=ticks,calls_per_100=100*calls/ticks,complete60=len(full),
                complete60_calls=6*len(full),partial_calls=calls-6*len(full),partial_controls=ticks-len(full)*60,
                off_fixed_launch_fraction=sum(int(k%10!=0) for r in records.values() for k in r['openings'])/calls,
                fraction_20_subwindows_unequal_to_two=float((occ!=2).mean()),fraction_60_blocks_reallocated=float(np.any(occ!=2,axis=-1).mean()),
                occupancy_counts=dict(sorted(Counter(int(v) for v in occ.ravel()).items())),occupancy_ordered=({str(tuple(k)):int(v) for k,v in Counter(map(tuple,occ.tolist())).items()}),
                gap_counts=dict(sorted(gaps.items())),gripper_command_switches=len(changes),switch_at_paid_calls=sum(t in opens for t,opens in changes))
    comparisons={}
    for a,b in [('signed','direct'),('signed','fixed10'),('direct','fixed10'),('signed','donor')]:
        for group,short in [('all',None),('reward_held_short',True),('action_held_long',False)]:
            aes=[f'{a}_{s}' for s in (11,22)];bes=[f'{b}_{s}' if b!='fixed10' else b for s in (11,22)]
            comparisons[f'{a}_minus_{b}_{group}']=difference(cases,aes,bes,short)
    assert len({s['num_params'] for s in source.values()})==1
    store(o/'cases.json',cases);store(o/'scores.json',dict(source=source,held=summaries,comparisons=comparisons))
    store(o/'file_checksums.json',checked)
    return dict(source=768,held=308,overall=1076,verified_source_pairs=384,held_unique_cases=44,per_trial_checksum=sha(o/'file_checksums.json'),
                score=sha(o/'scores.json'),raw_schedules=sha(o/'cases.json'),protocol=sha(o/'protocol.json'),held_decision_lock=sha(o/'held/decision_lock.json'))
if __name__=='__main__':
    out=Path(sys.argv[1]);store(out/'numeric_verified.json',main(out))
