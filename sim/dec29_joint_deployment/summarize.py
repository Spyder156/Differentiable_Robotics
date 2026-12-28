"""Verify every native control path and pair full-task returns within instruction and seed."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from protocol import sha,save

def estimate(d,mask):
    x=d[mask]
    score=x.mean(axis=(1,2));rng=np.random.default_rng(293011)
    draws=score[rng.integers(0,len(score),size=(20000,len(score)))].mean(1)
    return dict(mean=float(x.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),tasks=len(x),paired_rollouts=x.size,better=int((x>0).sum()),worse=int((x<0).sum()),per_seed=x.sum((0,2)).tolist())

def evaluate(root):
    protocol=json.loads((root/'native_protocol.json').read_text());lock=json.loads((root/'native_lock.json').read_text())
    assert lock['protocol']==sha(root/'native_protocol.json')
    for n,h in lock['parity'].items():assert h==sha(root/'parity'/(n+'.json'))
    tasks=sorted({(c['suite'],c['task']) for c in protocol['cases']});seeds=protocol['seeds'];inits=sorted({c['init'] for c in protocol['cases']})
    methods=[p+'_'+k for p in protocol['phases'] for k in protocol['kinds']]
    outcomes={key:np.full((len(tasks),len(seeds),len(inits)),-1,dtype=int) for key in methods}
    rows=[];native_starts=defaultdict(set);seen={};cameras=[];qt=[];source_files={}
    for c in protocol['cases']:
        for s in seeds:
            for m in methods:
                name=f'{m}_{s}';key=f"{c['suite']}_{c['task']:02d}_{c['init']:02d}_{name}"
                p=root/'records'/(key+'.npz')
                with np.load(p) as f:
                    n=int(f['steps']);success=int(f['success']);cut=f['cuts'].astype(int);q=f['q'];a=f['commands'];turn=f['turn'];tic=f['time'];frames=f['images']
                    assert 0<n<=c['horizon'] and (success or n==c['horizon']),key
                    assert q.shape==(n,8) and a.shape==(n,7) and turn.shape==(n,) and np.isfinite(q).all() and np.isfinite(a).all() and np.isfinite(turn).all(),key
                    assert np.max(np.abs(a))<=1.00001 and np.all(np.isin(a[:,6],[-1.,1.]))
                    assert tic.tolist()==list(range(0,n,8))+[n] and frames.shape==(len(tic),256,256,3)
                    assert np.array_equal(cut,np.unique(cut)) and cut[0]==0 and cut[-1]<n
                    for t in range(0,n,24):
                        blk=cut[(cut>=t)&(cut<t+24)]-t
                        assert blk[0]==0 and len(blk)<=2 and (len(blk)==2 or t+24>n)
                        if len(blk)==2:
                            assert 6<=blk[1]<=18 and (m.split('_')[1]!='fixed' or blk[1]==12),key
                    fp=str(f['initial']);img=str(f['initial_frame'])
                    import hashlib
                    assert hashlib.sha256(frames[0].tobytes()).hexdigest()==img
                    native_starts[c['suite'],c['task'],c['init']].add((fp,img));seen[(c['suite'],c['task'])]=str(f['language'])
                    outcomes[m][tasks.index((c['suite'],c['task'])),seeds.index(s),inits.index(c['init'])]=success
                    rows.append(dict(id=key,cohort=c['cohort'],suite=c['suite'],task=c['task'],instruction=str(f['language']),init=c['init'],seed=s,phase=m.split('_')[0],head=m.split('_')[1],success=success,controls=n,issues=len(cut),complete_blocks=n//24,first_inner_cut=int(cut[1]) if len(cut)>1 else '',
                        measured_hand_excursion_cm=100*float(np.linalg.norm(q[:,:3]-q[0,:3],axis=1).max()),measured_finger_span_range_mm=1000*float(np.ptp(q[:,6]-q[:,7])),gripper_command_switches=int(np.sum(a[1:,6]!=a[:-1,6])),initial_fingerprint=fp,initial_rgb=img,film='records/'+p.name))
                source_files[key]=sha(p)
    assert len(rows)==protocol['n']==576 and len(native_starts)==32 and all(len(v)==1 for v in native_starts.values())
    assert all((v>=0).all() for v in outcomes.values())
    with (root/'native_trials.csv').open('w',newline='') as stream:
        table=csv.DictWriter(stream,rows[0]);table.writeheader();table.writerows(rows)
    result={};pairs=[(f'joint_{k}',f'frozen_{k}') for k in protocol['kinds']]
    pairs += [(p+'_geometry',p+'_'+k) for p in protocol['phases'] for k in ('fixed','direct')]
    for cohort in ('source','withheld'):
        mask=np.array([(k[0]=='10')==(cohort=='withheld') for k in tasks])
        result[cohort]={}
        for m,x in outcomes.items():
            sel=x[mask];rr=[v for v in rows if v['cohort']==cohort and v['phase']+'_'+v['head']==m]
            result[cohort][m]=dict(success=int(sel.sum()),total=sel.size,per_seed=sel.sum((0,2)).tolist(),
                per_task=[dict(suite=k[0],id=k[1],language=seen[k],success=int(v.sum()),n=v.size) for k,v in zip([k for k,ok in zip(tasks,mask) if ok],sel)],
                controls=sum(v['controls'] for v in rr),plans=sum(v['issues'] for v in rr),complete_blocks=sum(v['complete_blocks'] for v in rr),
                median_measured_hand_excursion_cm=float(np.median([v['measured_hand_excursion_cm'] for v in rr])),median_finger_span_range_mm=float(np.median([v['measured_finger_span_range_mm'] for v in rr])),median_gripper_command_switches=float(np.median([v['gripper_command_switches'] for v in rr])))
        result[cohort]['comparisons']={a+'__minus__'+b:estimate(outcomes[a]-outcomes[b],mask) for a,b in pairs}
    audits=[]
    for n in lock['trained']:audits+=json.loads((root/'parity'/(n+'.json')).read_text())['windows']
    verification=dict(native_episodes=len(rows),unique_initial_states=len(native_starts),conditions_per_start=18,complete_blocks=sum(r['complete_blocks'] for r in rows),fresh_native_controls=sum(r['controls'] for r in rows),all_movies_checked=len(rows),parity_saved_windows=len(audits),lowest_camera_cache_cos=min(a['rgb_against_cached_min_cos'] for a in audits),
       max_live_action_error=max(a['live_vs_batched_native_command_max_error'] for a in audits),max_pixel_vs_cache_action_error=max(a['native_vs_saved_features_max_normalized_action_error'] for a in audits),protocol=sha(root/'native_protocol.json'),weights_and_program=sha(root/'native_lock.json'),trials=sha(root/'native_trials.csv'))
    save(root/'native_sha256.json',source_files);save(root/'native_results.json',dict(verified=verification,cohorts=result))
    print(json.dumps({k:{a:t['success'] for a,t in v.items() if a!='comparisons'} for k,v in result.items()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);evaluate(p.parse_args().root)
