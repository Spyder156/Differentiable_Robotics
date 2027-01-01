"""Local archive transport, blind feature publication, integrity and terminal grading."""
import hashlib,json,os
from pathlib import Path
import numpy as np
from attention_rollout_protocol import NATIVE,digest,dumps

def put(path,record):
    payload=dumps(record);path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():assert path.read_bytes()==payload,path
    else:
        tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()));tmp.write_bytes(payload);tmp.replace(path)

def sentinel():
    here=NATIVE/'raw/sentinel/spatial_t00_i19__stock.npz';old=NATIVE.parents[1]/'care_study/motor/foundation/native/spatial_0_19_unchanged.npz'
    with np.load(here)as a,np.load(old)as b:
        flag={'physics':str(a['initial'])==str(b['initial'][0]),'front':str(a['front_hash'][0])==str(b['initial'][1]),'wrist':str(a['wrist_hash'][0])==str(b['initial'][2]),'state':digest(a['q'][0].tobytes())==str(b['initial'][3]),'first_proposal':np.array_equal(a['proposals'][0],b['base'][0]),'calls':np.array_equal(a['pi_ticks'],b['starts']),'actions':np.array_equal(a['a'],b['actions']),'goal':bool(a['goal'])==bool(b['success'])}
        n=min(len(a['a']),len(b['actions']));d=np.abs(a['a'][:n]-b['actions'][:n]).max(1);p=np.abs(a['proposals'][0]-b['base'][0]);rec=dict(fields=flag,native_sha=digest(here.read_bytes()),archived_sha=digest(old.read_bytes()),first_action_drift=int(np.flatnonzero(d>0)[0])if np.any(d>0)else None,common_controls=n,first_plan_max=float(p.max()),all_action_max=float(d.max()),actual_goal=int(a['goal']),archived_goal=int(b['success']))
    put(NATIVE/'sentinel.json',rec);return rec

def numbers(p):
    with np.load(p,allow_pickle=False)as z:
        case=str(z['id']);n=int(z['steps']);arm=str(z['arm']);t=np.arange(n);a=z['a'];launch=z['pi_ticks'];up=z['plan_ticks'];orig=z['origin'];ix=np.searchsorted(up,t,side='right')-1
        assert launch[0]==0 and up[0]==0 and np.all(np.diff(launch)>0) and np.all(np.diff(up)>0)
        assert n==len(a)==len(orig) and len(z['q'])==len(z['front_hash'])==len(z['wrist_hash'])==n+1
        assert len(z['plans'])==len(z['passes'])==len(up) and len(z['proposals'])==len(launch)==len(z['seeds'])
        assert np.array_equal(orig,z['source_query'][ix]) and np.array_equal(z['slot'],t-orig) and (z['slot']<10).all()
        actual=z['plans'][ix,z['slot']].copy();candidate=int(z['candidate']);sgn=int(z['perturb'])if 'perturb'in z else 0
        if sgn:
            mask=(t>=candidate-4)&(t<candidate);actual[mask,0]=np.clip(actual[mask,0].astype(np.float64)+.15*sgn,-1,1)
        np.testing.assert_array_equal(actual,a);models=str(z['model']);depth=int(z['depth']);cadence=int(z['cadence'])
        kinds=z['update_kind'].tolist();checks=z['inspect_ticks'];events=z['event_ticks']
        count_regular=kinds.count('regular');count_extra=kinds.count('extra_refresh');count_second=kinds.count('cached_second');assert len(launch)==count_regular+count_extra
        np.testing.assert_array_equal(up[np.array(kinds)=='regular'],np.arange(0,n,cadence))
        if arm.startswith(('turn_','direct_','schedule_','rollingturn_','rollinglatest_','creditturn_','creditstate_')):
            np.testing.assert_array_equal(checks,np.arange(4,n,10));assert len(events)==count_extra+count_second
            for b in range(n//40):
                assert np.sum(events//40==b)==1
                assert np.sum(launch//40==b)==(5 if arm.endswith('_refresh') else 4)
                assert z['passes'][up//40==b].sum()==5
                assert np.sum(checks//40==b)==4
            if 'extra_encoded_windows' in z:assert int(z['extra_encoded_windows'])==3*len(checks)
            if 'aligned_stereo_times' in z:assert int(z['aligned_stereo_times'])==5*len(checks)
        return dict(id=case,arm=arm,suite=str(z['suite']),task=int(z['task']),layout=int(z['layout']),goal=bool(z['goal']),steps=n,pi_calls=len(launch),passes=int(z['passes'].sum()),inspections=len(checks),total_recurrent_passes=int(z['passes'].sum())+len(checks),reached=bool(z['reached']),extra_queries=count_extra,cached_passes=count_second,normal_queries=count_regular,initial=str(z['initial']),front0=str(z['front_hash'][0]),wrist0=str(z['wrist_hash'][0]),q0=sha(z['q'][0]),model_sha=str(z['model_sha']),producer=str(z['sim_code_sha']),digest=digest(p.read_bytes()),event_ticks=events.tolist())

def sha(a):return digest(np.ascontiguousarray(a).tobytes())

def prefix(p,base):
    with np.load(p)as z,np.load(base)as ref:
        moment=int(z['candidate']);n=min(moment,int(z['steps']),int(ref['steps']));strict={}
        for k in ('a','q','front_hash','wrist_hash','origin','slot'):
            end=n+(k in ('q','front_hash','wrist_hash'));strict[k]=bool(np.array_equal(z[k][:end],ref[k][:end]))
        for k,i in [('proposals','pi_ticks'),('plans','plan_ticks'),('seeds','pi_ticks')]:strict[k]=bool(np.array_equal(z[k][z[i]<n],ref[k][ref[i]<n]))
        for k in ('initial','fork_state','reached'):strict[k]=bool(np.array_equal(z[k],ref[k]))
        return strict

_CHECKED_RELEASES = set()


def open_allowed(stage):
    if stage not in ('test','disturbed') or stage in _CHECKED_RELEASES:
        return True
    study=NATIVE.parent
    selector=study/'selector'
    sel=selector/stage
    needed=[sel/'decision_lock.json',sel/'all_choices_lock.json',sel/'decisions.json',sel/'observed.npz']
    if stage=='test':
        needed.extend([study/'attention_credit/held_lock.json',study/'attention_credit/history_lock.json'])
    else:
        needed.append(NATIVE/'disturbed_extra_release.json')
    if not all(p.is_file() and p.stat().st_size for p in needed):
        return False
    read=lambda p:json.loads(p.read_text())
    checksum=lambda p:digest(p.read_bytes())
    try:
        final=read(sel/'all_choices_lock.json')
        primary=read(sel/'decision_lock.json')
        choices=read(sel/'decisions.json')
        expected=[j['case']['id'] for j in read(NATIVE/'manifests'/(stage+'.json'))['jobs'] if j['arm']=='carry']
        assert set(choices['ids'])==set(expected) and len(choices['ids'])==len(expected)
        assert final['count']==len(expected) and final['primary']==checksum(sel/'decision_lock.json')
        assert primary['sha256']==checksum(sel/'decisions.json')
        assert primary['weights_lock']==checksum(selector/'models/weights_lock.json')
        assert primary['sensors']==final['sensors']==checksum(sel/'observed.npz')
        assert all(final['secondary'][family]['choices']==checksum(sel/(family+'_decisions.json')) for family in ('time','imitation'))
        if stage=='test':
            cred=study/'attention_credit';lock=read(cred/'held_lock.json')
            assert set(lock['all_ids'])==set(expected) and lock['training_sha']==checksum(cred/'training.json')
            assert all(checksum(NATIVE/'forks/test/exposed'/(k+'.npz'))==v for k,v in lock['digests'].items())
        else:
            extra=read(NATIVE/'disturbed_extra_release.json')
            assert extra.get('authorized') is True and extra.get('basis')
    except (FileNotFoundError,json.JSONDecodeError):
        return False
    _CHECKED_RELEASES.add(stage)
    return True

def fork_release(stage,partial=False):
    manifest=NATIVE/'manifests'/f'{stage}.json';m=json.loads(manifest.read_text());folder=NATIVE/'raw'/stage;records=[];ids=[]
    for job in m['jobs']:
        if job['case']['id']not in ids:ids.append(job['case']['id'])
    if not open_allowed(stage):raise RuntimeError('Blind decision receipts pending')
    for cid in ids:
        paths={arm:folder/(cid+'__'+arm+'.npz')for arm in ('carry','extra_pass','refresh')}
        if not all(p.is_file()for p in paths.values()):
            if partial:continue
            raise FileNotFoundError(cid)
        scored={a:numbers(p)for a,p in paths.items()};c=scored['carry'];match={a:prefix(p,paths['carry'])for a,p in paths.items()}
        assert all(r['model_sha']==m['model_sha']['two_11'] and r['producer']==m['producer']for r in scored.values())
        strict=all(all(checks.values())for checks in match.values())
        records.append(dict(id=cid,suite=c['suite'],task=c['task'],layout=c['layout'],reached=c['reached'],strict=strict,arms=scored,prefix_equality=match))
    dest=NATIVE/'forks'/stage
    if partial:
        if records:put(dest/'partial'/f'{len(records):03}.json',records)
    else:
        put(dest/'rewards.json',records);put(dest/'verified.json',dict(enrolled=len(ids),reached=sum(r['reached']for r in records),strict_reached=sum(r['strict']and r['reached'] for r in records),physical_futures=3*len(ids),rewards_sha=digest((dest/'rewards.json').read_bytes()),jobs_sha=digest(manifest.read_bytes()),producer=m['producer'],parent=m['model_sha']['two_11']))
    return len(records)

if __name__=='__main__':
    import sys
    print(fork_release(sys.argv[1], '--partial' in sys.argv[2:]))
