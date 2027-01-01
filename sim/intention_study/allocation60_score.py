"""Verify every source and held artifact, then estimate paired goal and schedule effects."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
from functools import lru_cache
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

@lru_cache(maxsize=None)
def ways(total,k):
    """Bounded composition count, by inclusion-exclusion independently of the simulator DP."""
    if k==0:return int(total==0)
    v=total-k
    if v<0:return 0
    return sum((-1)**j*math.comb(k,j)*math.comb(v-20*j+k-1,k-1) for j in range(min(k,v//20)+1))

@lru_cache(maxsize=None)
def option_counts(phase,last,remaining):
    age=phase-last
    if not remaining:return 0,int(60-last<=20)
    a=ways(60-phase,remaining) if age<=20 else 0
    b=sum(ways(60-last-gap,remaining) for gap in range(age+1,21))
    return a,b

def neutral_clock(seed,n):
    launch=[]
    for t in range(n):
        phase=t%60
        if phase==0:
            last=0;remaining=5;launch.append(t);continue
        op,wait=option_counts(phase,last,remaining)
        u=(int.from_bytes(hashlib.sha256(f'alloc60-open/{seed}/{t}'.encode()).digest()[:8],'big')+.5)/2**64
        if u<op/(op+wait):
            launch.append(t);last=phase;remaining-=1
    return launch


def exact_neutral():
    total=ways(60,6)
    transition={(0,(1,0,0)):1}
    for ordinal in range(1,6):
        nxt=Counter()
        for (phase,occ),count in transition.items():
            for gap in range(1,21):
                t=phase+gap
                if t>=60 or not ways(60-t,6-ordinal):continue
                cell=list(occ);cell[t//20]+=1
                nxt[t,tuple(cell)]+=count
        transition=nxt
    occup=Counter()
    for (t,occ),count in transition.items():occup[occ]+=count
    assert sum(occup.values())==total
    marginal=[1.]+[sum(ways(t,j)*ways(60-t,6-j) for j in range(1,6))/total for t in range(1,60)]
    assert abs(sum(marginal)-6)<1e-9
    return dict(feasible_calendars=total,expected_phase_open_probability=marginal,
                fraction_blocks_reallocated=1-occup[(2,2,2)]/total,
                subdivision_probability=[sum(count*sum(v==k for v in occ) for occ,count in occup.items())/(3*total) for k in range(7)],
                gap_probability=[ways(60-g,5)/total for g in range(1,21)])

def verify_law(z):
    opens=set(z['launch'].tolist());n=int(z['steps']);cs=[];bs=[];ps=[];events=[]
    for t in range(n):
        phase=t%60
        if not phase:
            assert t in opens
            last=0;rem=5
            continue
        a,b=option_counts(phase,last,rem)
        assert a if t in opens else b
        if a and b:
            cs.append(t);bs.append([(phase-last)/20,rem/5,phase/60]);ps.append(math.log(a/b));events.append(int(t in opens))
        if t in opens:last=phase;rem-=1
    if str(z['clock'])=='live':
        np.testing.assert_array_equal(z['candidate'],cs)
        np.testing.assert_allclose(z['budget'],np.asarray(bs).reshape(-1,3),rtol=1e-6)
        np.testing.assert_allclose(z['prior'],ps,rtol=1e-6)
        np.testing.assert_array_equal(z['event'],events)
        seed=int(z['noise_seed'])
        uniforms=[(int.from_bytes(hashlib.sha256(f'alloc60-open/{seed}/{t}'.encode()).digest()[:8],'big')+.5)/2**64 for t in cs]
        np.testing.assert_array_equal(np.asarray(uniforms)<(1/(1+np.exp(-z['old_logit']))),events)
    else:assert len(z['candidate'])==0

def checkpoint_state(path):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=True)['head']
    h=hashlib.sha256()
    for k,arr in sorted(state.items()):
        h.update(k.encode());h.update(np.ascontiguousarray(arr.numpy()).tobytes())
    return h.hexdigest()

def trace(path,weights,motor_id,retained):
    with np.load(path,allow_pickle=False) as z:
        start=str(z['start']);end=int(z['goal']);n=int(z['steps']);opens=z['launch'].astype(int);a=z['a']
        assert str(z['motor_sha'])==motor_id and str(z['policy_sha'])==weights
        ids=opens.searchsorted(np.arange(n),'right')-1
        np.testing.assert_array_equal(a,z['plans'][ids,np.arange(n)-opens[ids]])
        blocks=block_measure(opens,n);verify_law(z)
        if not retained:return dict(start=start,end=end)
        assert bool(z['clauses'][-1].all())==bool(end)
        occupancy=[np.bincount(x//20,minlength=3).tolist() for x in blocks]
        change=np.flatnonzero(a[1:,6]!=a[:-1,6])+1
        grsp=z['grasp'];rst=z['rise'];targets=z['targets'].astype(int)
        # Production metrics store a boolean target vector or IDs depending on the simulator.
        assert grsp.shape==rst.shape and grsp.shape[0]==n+1
        return dict(initialized_same_draw_openings=neutral_clock(int(z['noise_seed']),n) if str(z['clock'])=='live' else [],id=str(z['id']),suite=str(z['suite']),task=int(z['task']),layout=int(z['layout']),start=start,goal=end,ticks=n,openings=opens.tolist(),
                full_blocks=[x.tolist() for x in blocks],occupancy=occupancy,gripper_change_ticks=change.tolist(),complete_ticks=(n//60)*60,
                named_target_observed=bool(len(targets)),named_grasp=bool(grsp[:,targets].any()) if len(targets) else False,named_25mm_lift=bool(((rst[:,targets]>=.025)&grsp[:,targets]).any()) if len(targets) else False,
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
    checked={};cases={};source={};clock_states={};modes=('signed','direct')
    def check(path,target):
        p=o/path;value=sha(p);assert value==target,path;checked[str(path)]=value;return p
    for seed in (11,22):
        for mode in modes:
            a=f'{mode}_{seed}';p=o/'models'/f'{a}.json';rc=read(p);check(Path('models')/f'{a}.pt',rc['sha256']);assert lock['models'][a]==rc['sha256']
            checked[str(p.relative_to(o))]=sha(p)
            clock_states[a]=checkpoint_state(o/'models'/f'{a}.pt')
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
                pol=clock_states[f'{which}_{sed}']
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
                named_eligible=sum(r['named_target_observed'] for r in records.values()),named_grasp=sum(r['named_grasp'] for r in records.values()),named_25mm_lift=sum(r['named_25mm_lift'] for r in records.values()),
                gap_counts=dict(sorted(gaps.items())),gripper_command_switches=len(changes),switch_at_paid_calls=sum(t in opens for t,opens in changes))
    for method in ('signed','direct'):
        for seed in (11,22):
            tag=f'{method}_{seed}';rs=list(cases[tag].values())
            trained=[np.asarray(b) for r in rs for b in r['full_blocks']]
            initial=[b for r in rs for b in block_measure(np.asarray(r['initialized_same_draw_openings']),r['ticks'])]
            assert len(trained)==len(initial)
            occ=np.array([np.bincount(q//20,minlength=3) for q in initial])
            ph=lambda rows: (np.bincount(np.concatenate(rows),minlength=60)/len(rows)).tolist()
            summaries[tag]['initialized_same_draw']=dict(complete_blocks=len(initial),
                fraction_blocks_reallocated=float(np.any(occ!=2,axis=1).mean()),
                fraction_schedules_changed=float(np.mean([not np.array_equal(x,y) for x,y in zip(trained,initial)])),
                paid_ticks_in_common_fraction=float(np.mean([len(set(x)&set(y))/6 for x,y in zip(trained,initial)])),
                initial_phase_open_probability=ph(initial),deployed_phase_open_probability=ph(trained),
                initial_occupancy_counts=dict(sorted(Counter(int(v) for v in occ.ravel()).items())))
    comparisons={}
    for a,b in [('signed','direct'),('signed','fixed10'),('direct','fixed10'),('signed','donor')]:
        for group,short in [('all',None),('reward_held_short',True),('action_held_long',False)]:
            aes=[f'{a}_{s}' for s in (11,22)];bes=[f'{b}_{s}' if b!='fixed10' else b for s in (11,22)]
            comparisons[f'{a}_minus_{b}_{group}']=difference(cases,aes,bes,short)
    assert len({s['num_params'] for s in source.values()})==1
    store(o/'cases.json',cases);store(o/'scores.json',dict(source=source,held=summaries,comparisons=comparisons,exact_neutral=exact_neutral()))
    store(o/'file_checksums.json',checked)
    return dict(source=768,held=308,overall=1076,verified_source_pairs=384,held_unique_cases=44,per_trial_checksum=sha(o/'file_checksums.json'),
                score=sha(o/'scores.json'),raw_schedules=sha(o/'cases.json'),protocol=sha(o/'protocol.json'),execution=sha(o/'runtime.json'),example_rule=sha(o/'display_protocol.json'),held_decision_lock=sha(o/'held/decision_lock.json'))
if __name__=='__main__':
    out=Path(sys.argv[1]);store(out/'numeric_verified.json',main(out))
