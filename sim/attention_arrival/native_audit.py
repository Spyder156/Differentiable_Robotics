"""Verify applied commands, fork equality, paid calls and release only authorized endpoints."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from native_archive import H, N, SPLITS, rows, save, digest


def numbers(path, case, arm, spec):
    with np.load(path,allow_pickle=False) as z:
        assert (str(z['id']),str(z['arm']),str(z['parent']),str(z['protocol']))==(case['id'],arm,spec['parent'],spec['protocol'])
        assert str(z['adapter_sha'])==spec.get(arm,'')
        goal=bool(z['goal']);n=int(z['steps']);t=np.arange(n);fork=case['fork']
        reached=bool(z['reached']);assert reached==(n>fork)
        ticks=z['plan_ticks'];source=z['source_query'];pi=z['pi_ticks'];kinds=z['update_kind'];slots=z['slot'];a=z['a']
        assert len(a)==n and len(z['q'])==len(z['front_hash'])==len(z['wrist_hash'])==n+1
        events=[fork] if reached and arm!='carry' else []
        np.testing.assert_array_equal(z['event_ticks'],events)
        np.testing.assert_array_equal(z['inspect_ticks'],[fork] if reached else [])
        extra_query=int(arm=='refresh' and reached)
        expected_pi=sorted(list(range(0,n,8))+([fork] if extra_query else []));np.testing.assert_array_equal(pi,expected_pi)
        np.testing.assert_array_equal(ticks[kinds=='regular'],np.arange(0,n,8))
        assert len(z['proposals'])==len(z['seeds'])==len(pi)
        ix=np.searchsorted(ticks,t,side='right')-1
        np.testing.assert_array_equal(slots,t-source[ix]);assert np.all((slots>=0)&(slots<10))
        command=z['plans'][ix,slots];np.testing.assert_array_equal(command,z['requested'])
        execute=command.copy();m=(t>=fork-8)&(t<fork)
        if case['shift']=='lag':execute[m]=command[t[m]-4]
        if case['shift']=='drift':
            # NumPy 1.26 on the physical worker promotes scalar + Python float to float64.
            j=case['axis'];execute[m,j]=np.clip(command[m,j].astype(np.float64)+.45*case['sign'],-1,1)
        m=(t>=fork-4)&(t<fork)
        if case.get('perturb',0):execute[m,0]=np.clip(execute[m,0].astype(np.float64)+.15*case['perturb'],-1,1)
        np.testing.assert_array_equal(a,execute);assert np.isfinite(a).all()
        subpasses=int(z['cached_passes'])+int(z['arrival_passes'])+int(z['stale_passes']);assert subpasses==int(arm in ('extra_pass','arrival','stale') and reached)
        assert int(z['motor_passes'])==len(pi)+subpasses
        if arm in ('arrival','stale') and reached:
            i=np.flatnonzero(ticks==fork).item();np.testing.assert_array_equal(z['plans'][i,:4],z['plans'][i-1,:4])
        return dict(id=case['id'],arm=arm,goal=goal,steps=n,pi_calls=len(pi),passes=int(z['motor_passes']),inspections=int(reached),total_recurrent_passes=int(z['motor_passes'])+int(reached),extra_queries=extra_query,cached_passes=int(z['cached_passes']),arrival_passes=int(z['arrival_passes']),stale_passes=int(z['stale_passes']),new_camera_passes=int(z['new_camera_passes']),stale_camera_passes=int(z['stale_camera_passes']),event_ticks=events,sha256=digest(path))


def prefix(path,ref,case):
    with np.load(path,allow_pickle=False) as a,np.load(ref,allow_pickle=False) as b:
        n=min(case['fork'],int(a['steps']),int(b['steps']));equal={}
        for k in ('q','front_hash','wrist_hash','a','requested','slot'):
            m=n+(k in ('q','front_hash','wrist_hash'));equal[k]=np.array_equal(a[k][:m],b[k][:m])
        for k,clock in [('proposals','pi_ticks'),('plans','plan_ticks'),('seeds','pi_ticks')]:
            equal[k]=np.array_equal(a[k][a[clock]<n],b[k][b[clock]<n])
        for k in ('initial','fork_state','reached'):equal[k]=np.array_equal(a[k],b[k])
        if not bool(a['reached']) or not bool(b['reached']):equal['unreached_duration']=int(a['steps'])==int(b['steps'])
        return equal


def inspect_exposure(path,carry,case):
    with np.load(path,allow_pickle=False) as x,np.load(carry,allow_pickle=False) as z:
        assert str(x['id'])==case['id'] and bool(x['reached'])==bool(z['reached'])
        assert not {'goal','success','steps','end','future','return'}&set(x.files)
        if bool(x['reached']):
            t=case['fork'];np.testing.assert_array_equal(x['q9'],z['q'][t-8:t+1]);np.testing.assert_array_equal(x['prev9'],z['a'][t-9:t]);np.testing.assert_array_equal(x['applied_four'],z['a'][t-4:t]);np.testing.assert_array_equal(x['rgb9'][::2],x['rgb5']);np.testing.assert_array_equal(x['rgb5'][-3:],x['rgb']);np.testing.assert_array_equal(x['rgb9'][[0,2,4]],x['launch_rgb']);assert x['h'].shape==(10,96) and x['z_obs'].shape==(3,96)
        return bool(z['reached'])


def publish(split,spec):
    dest=N/'forks'/split
    if (dest/'verified.json').exists():return True
    if split=='test':assert (N/'held_release_authorization.json').exists()
    cases=rows(spec,split);arms=spec['arms'][split];records=[]
    for case in cases:
        cid=case['id'];cache=dest/'checked'/(cid+'.json')
        if cache.is_file():records.append(json.loads(cache.read_text()));continue
        paths={a:N/'raw'/split/f'{cid}__{a}.npz' for a in arms};exp=dest/'exposed'/(cid+'.npz')
        receipts={a:N/'hashes'/split/f'{cid}__{a}.json' for a in arms}
        if not all(p.exists() for p in [*paths.values(),*receipts.values(),exp]):continue
        counts={a:numbers(p,case,a,spec) for a,p in paths.items()}
        for a,r in counts.items():assert r['sha256']==json.loads(receipts[a].read_text())['raw_sha256']
        pre={a:prefix(p,paths['carry'],case) for a,p in paths.items()};reached=inspect_exposure(exp,paths['carry'],case)
        row=dict(id=cid,suite=case['suite'],task=case['task'],layout=case['layout'],group=case['group'],band=case['band'],condition=case['condition'],reached=reached,strict=all(all(x.values()) for x in pre.values()),arms=counts,prefix_equality=pre,sensor_sha256=digest(exp))
        save(cache,row);records.append(row)
    if records:save(dest/'partial'/f'{len(records):03}.json',records)
    if len(records)!=len(cases):return False
    save(dest/'rewards.json',records);save(dest/'verified.json',dict(enrolled=len(cases),reached=sum(x['reached'] for x in records),strict_reached=sum(x['strict'] and x['reached'] for x in records),physical_futures=len(records)*len(arms),rewards_sha=digest(dest/'rewards.json'),jobs_sha=digest(N/'deployment.json'),producer=spec['native'],parent=spec['parent']))
    return True


def authority(spec):
    c=H/'attention_arrival/selector_coverage';joint=c/'combined_lock.json'
    if not joint.is_file():return False
    r=json.loads(joint.read_text());assert r['registration']==digest(c/'protocol.json');expected={row['id'] for row in rows(spec,'test')}
    assert r['weights_lock']==digest(c/'models/weights_lock.json')
    original=H/'attention_motor/selector/disturbed/all_choices_lock.json';assert r['original_preexisting']==digest(original)
    for key in ('arrival_test','original_disturbed'):
        lock=c/key/'decision_lock.json';assert r[key]==digest(lock);d=json.loads(lock.read_text());assert d['weights_lock']==r['weights_lock'] and d['enrolled']==66
        if key=='arrival_test':assert d['observed']=={'combined':digest(c/'sensors/test/sensor_lock.json')}
        else:
            folder=H/'attention_motor/selector/disturbed';assert d['observed']=={'base':digest(folder/'sensor_lock.json'),'time':digest(folder/'time_verified.json')}
        choices=c/key/'decisions.json';assert digest(choices)==d['decisions'];v=json.loads(choices.read_text());assert set(v['ids'])==expected
    save(N/'held_release_authorization.json',dict(authorized=True,combined_sha256=digest(joint),**r));return True


def decrypt(spec):
    raw=N/'raw/test';raw.mkdir(parents=True,exist_ok=True);key=N/'embargo_key';all_done=True
    for c in rows(spec,'test'):
        for a in spec['arms']['test']:
            stem=f"{c['id']}__{a}";out=raw/(stem+'.npz');receipt=N/'hashes/test'/(stem+'.json');src=N/'sealed/test'/(stem+'.npz.cms')
            if out.exists():continue
            if not src.exists() or not receipt.exists():all_done=False;continue
            rec=json.loads(receipt.read_text());assert digest(src)==rec['cipher_sha256'];tmp=out.with_suffix('.part')
            subprocess.run(['openssl','cms','-decrypt','-binary','-inform','DER','-inkey',str(key/'private.pem'),'-recip',str(key/'public.pem'),'-in',str(src),'-out',str(tmp)],check=True)
            assert digest(tmp)==rec['raw_sha256'];tmp.replace(out)
    return all_done


def original():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe'))
    from attention_rollout_escrow import unseal
    from attention_rollout_publication import fork_release
    base=H/'attention_motor/native';release=base/'disturbed_extra_release.json'
    if not release.is_file():save(release,dict(authorized=True,basis='Additional source-trained choices on both complete held rosters: '+digest(N/'held_release_authorization.json')))
    if not (base/'forks/disturbed/verified.json').exists():
        assert unseal('disturbed');assert fork_release('disturbed')==66


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','held']);args=p.parse_args();spec=json.loads((N/'deployment.json').read_text())
    while True:
        if args.mode=='source':
            fit=publish('fit',spec);validation=publish('validation',spec)
            if fit and validation:return
        elif authority(spec):
            original()
            if decrypt(spec) and publish('test',spec):return
        time.sleep(13)

if __name__=='__main__':main()
