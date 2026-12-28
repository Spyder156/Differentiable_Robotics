"""Audit complete native paths and estimate paired task-level uncertainty."""
from collections import defaultdict
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from protocol import LENGTH,sha,save

def gap(q):return abs(q[...,6]-q[...,7])
def taskstat(rows,values):
    by=defaultdict(list)
    for r,v in zip(rows,values):by[(r['suite'],r['task'])].append(float(v))
    a=np.array([np.mean(z)for z in by.values()])
    if not len(a):return None
    draw=np.random.default_rng(294379).integers(len(a),size=(12000,len(a)));ci=np.quantile(a[draw].mean(1),[.025,.975])
    return dict(mean=float(a.mean()),total=float(sum(values)),n=len(values),task_count=len(a),task95=ci.tolist())

def pair_info(q,imgs):
    hand=1000*np.linalg.norm(q[0,:,:3]-q[1,:,:3],axis=-1);jaw=1000*abs(gap(q[0])-gap(q[1]));end_rgb=float(abs(imgs[0,-1].astype('i2')-imgs[1,-1].astype('i2')).mean());sep=float(hand[6:43].mean())
    return dict(endpoint_hand_difference_mm=float(hand[-1]),endpoint_jaw_difference_mm=float(jaw[-1]),endpoint_rgb_difference=end_rgb,midroute_hand_separation_mm=sep,matched=bool(hand[-1]<=2 and jaw[-1]<=2 and end_rgb<=1 and sep>15))

def metrics(q,g,alt,ref_cam,cam):
    from scipy.spatial.transform import Rotation
    hand=1000*np.linalg.norm(q[:,:3]-g[:,:3],axis=-1)
    alternate=1000*np.linalg.norm(q[:,:3]-alt[:,:3],axis=-1);jaw=1000*np.abs(gap(q)-gap(g))
    ang=(Rotation.from_rotvec(q[:,3:6]).inv()*Rotation.from_rotvec(g[:,3:6])).magnitude()*180/np.pi
    rms=lambda v:float(np.sqrt(np.mean(v*v)))
    e=rms(hand[1:]);other=rms(alternate[1:]);early=rms(hand[1:25]);mid=rms(hand[25:49]);endbool=(hand[-1]<=5 and jaw[-1]<=5);idx=[12,24,36,48];good=(hand[idx]<=12).all()
    return dict(hand_rmse_mm=e,jaw_rmse_mm=rms(jaw[1:]),angular_rmse_degrees=rms(ang[1:]),early_hand_rmse_mm=early,late_motion_rmse_mm=mid,final_hand_mm=float(hand[-1]),final_jaw_mm=float(jaw[-1]),other_hand_rmse_mm=other,own_preference_margin_mm=other-e,own_order=float(1 if other>e+1e-6 else .5 if abs(e-other)<=1e-6 else 0),clear_own=int(other-e>2),terminal_hit=int(endbool),whole_hit=int(good and endbool),
                strict_grip_whole_hit=int(good and endbool and (jaw[idx]<=7).all()),tight_whole_hit=int((hand[idx]<=6).all()and endbool),medium_whole_hit=int((hand[idx]<=8).all()and endbool),rgb_mae=float(np.abs(ref_cam.astype('i2')-cam.astype('i2')).mean())),np.stack([hand,jaw,ang],axis=0)

def analyze(root,single=False):
    spec=json.loads((root/'protocol.json').read_text());cases=[r for r in spec['cases'] if r['split']=='test'];out=root/'test';rows=[];curves=defaultdict(list);toinfo={};receipts={};checks=0;native_flags=defaultdict(int);disturb=[];tokens=[];progress_paths={};swap_count=0;codec=[];all_methods=None
    for r in cases:
        file=out/(r['key']+'.npz')
        with np.load(file)as f:
            im=f['rgb'];Q=f['q'];act=f['actions'];req=f['requested'];G=f['goal_q'];I=f['goal_rgb'];names=f['methods'].tolist();all_methods=names
            if not single:assert str(f['launch'])==sha(root/'launch.json')
            else:assert str(f['launch'])==sha(root/'launch.json') and f['tokens'].shape==(2,len(names),96)
            assert np.all(Q[:,:,:, :].shape==np.array([2,len(names),65,8]))
            oracle=names.index('demonstration');assert np.array_equal(G,Q[:,oracle]) and np.array_equal(I,im[:,oracle]) and np.array_equal(f['goal_end'],f['end'][:,oracle])
            pair=pair_info(G,I);toinfo[r['key']]=pair;checks+=int(f['shared_prefix_checks'])
            receipts[r['key']]=dict(packet=sha(file),start=f['start'].tolist(),end_oracle=f['goal_end'].tolist())
            for o in (0,1):
                rr=dict(case=r['key'],suite=r['suite'],task=r['task'],init=r['init'],family=r['family'],order=o,matched=pair['matched'],arms={})
                for a,n in enumerate(names):
                    rr['arms'][n],trace=metrics(Q[o,a],G[o],G[1-o],I[o],im[o,a]);curves[n].append(trace)
                    native_flags[n]+=int(f['done'][o,a].any())
                rows.append(rr)
                if single:
                    for k in ('direct','geometry'):
                        p=names.index(k+'_token');sw=names.index(k+'_token_swapped')
                        assert np.array_equal(f['tokens'][o,sw],f['tokens'][1-o,p]) and np.array_equal(act[o,sw],act[1-o,p]) and np.array_equal(Q[o,sw],Q[1-o,p]);swap_count+=1
                    for n in ('geometry_token','static_token','direct_token','codec_ceiling'):
                        v=f['tokens'][o,names.index(n)];vo=f['tokens'][1-o,names.index(n)];tokens.append(dict(case=r['key'],order=o,method=n,magnitude=float(np.linalg.norm(v)),opposite_token_distance=float(np.linalg.norm(v-vo)),sha=hashlib.sha256(v.tobytes()).hexdigest()))
                else:
                    j=names.index('geometry_swapped');k=names.index('ordered_geometry');assert np.array_equal(act[o,j],act[1-o,k])and np.array_equal(Q[o,j],Q[1-o,k]);swap_count+=1
                    for arm,control in [('geometry_impulse','ordered_geometry'),('direct_impulse','ordered_direct')]:
                        ia,ib=names.index(arm),names.index(control);assert np.array_equal(Q[o,ia,:18],Q[o,ib,:18]) and np.array_equal(act[o,ia,:17],act[o,ib,:17]);assert np.max(abs(req[o,ia,17:20,:2]-act[o,ia,17:20,:2]))>.2
                        dist=1000*np.linalg.norm(Q[o,ia,:,:3]-Q[o,ib,:,:3],axis=-1);disturb.append(dict(case=r['key'],suite=r['suite'],task=r['task'],order=o,model=arm,matched=pair['matched'],from_clean_mm={str(t):float(dist[t])for t in [17,20,28,36,48,64]}))
            if not single:
                ep=names.index('geometry_endpoint');assert np.array_equal(act[0,ep],act[1,ep]) and np.array_equal(Q[0,ep],Q[1,ep])
    N=len(rows);assert N==(32 if single else 64)
    cohorts={'all':rows,'matched':[r for r in rows if r['matched']]}
    for fam in ('loop','excursions'):cohorts[fam]=[r for r in rows if r['matched']and r['family']==fam]
    for suite in ('90','10'):cohorts['libero'+suite]=[r for r in rows if r['matched']and r['suite']==suite]
    pairs=[('geometry_token','direct_token'),('geometry_token','static_token'),('geometry_token','geometry_token_swapped'),('direct_token','direct_token_swapped'),('geometry_token','geometry_token_zero_spatial'),('geometry_token','geometry_token_zero_time'),('geometry_token','geometry_token_erased'),('geometry_token','codec_ceiling')] if single else [('ordered_geometry','ordered_direct'),('ordered_geometry','fixed_direct'),('ordered_direct','fixed_direct'),('ordered_geometry','geometry_swapped'),('ordered_geometry','geometry_swapped_area'),('ordered_geometry','geometry_zero_area'),('ordered_geometry','geometry_endpoint'),('ordered_geometry','geometry_scrambled'),('ordered_geometry','measured_reference'),('geometry_impulse','ordered_geometry'),('direct_impulse','ordered_direct')]
    totals={};contrasts={};two={}
    for g,rr in cohorts.items():
        if not rr: continue
        totals[g]={n:{m:taskstat(rr,[r['arms'][n][m] for r in rr])for m in rr[0]['arms'][n]}for n in all_methods}
        contrasts[g]={a+' minus '+b:{m:taskstat(rr,[r['arms'][a][m]-r['arms'][b][m]for r in rr])for m in ('hand_rmse_mm','jaw_rmse_mm','whole_hit','terminal_hit','own_preference_margin_mm','clear_own','final_hand_mm')}for a,b in pairs}
        hist=defaultdict(list)
        for r in rr:hist[r['case']].append(r)
        two[g]={m:taskstat([v[0]for v in hist.values()],[int(len(v)==2 and all(w['arms'][m]['clear_own']for w in v))for v in hist.values()])for m in all_methods}
    audit=dict(starts=len(cases),tasks=len({(r['suite'],r['task'])for r in rows}),goals=N,matched_start_count=sum(v['matched']for v in toinfo.values()),rollouts=N*len(all_methods),controls_per_rollout=64,native_goal_paths=N,computed_tokens_per_learned_rollout=1 if single else None,
               matched_fingerprint_replays=checks,nonidentical_shared_prefixes=0,exact_swapped_replicas=swap_count,fully_reproduced_demonstration_count=N,per_case=toinfo,packet_receipts=receipts,original_language_task_done=dict(native_flags))
    curves_out={n:dict(mean_over_prompts=np.mean(v,axis=0).round(5).tolist(),labels=['hand_mm','jaw_mm','angle_deg'],ticks=list(range(65)))for n,v in curves.items()}
    if disturb:
        audit['disturbance']={k:{str(t):taskstat([r for r in disturb if r['model']==k], [r['from_clean_mm'][str(t)]for r in disturb if r['model']==k])for t in (17,20,28,36,48,64)}for k in ('geometry_impulse','direct_impulse')}
        save(root/'physical_impulse_rows.json',disturb)
    if tokens:save(root/'token_receipts.json',tokens)
    save(root/'per_tick.json',curves_out);save(root/'physical_rows.json',rows);save(root/'scores.json',dict(audit=audit,arms=totals,paired=contrasts,both_correct_at_start=two,signs='Smaller RMSE and errors are better; positive own preference means the measured hand path was closer to the requested route. clear_own requires a margin above 2 mm. The paired confidence intervals resample task IDs, keeping both orders within each physical start.'))
    return audit

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--single',action='store_true');a=p.parse_args();analyze(a.root,a.single)
