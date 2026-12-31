"""Measure what the robot actually does during its first controlled four-tick pulse."""
import argparse
import numpy as np
from register import ROOT,cases,seal,sha


def measure(group):
    rows=[]
    for case in cases('calibration'if group=='calibration'else'final'):
        paths={mode:ROOT/(group if group=='calibration'else('reference'if mode=='normal'else'constant'))/'branches'/(case['id']+'_fixed-'+mode+'.npz')
               for mode in ('normal','slow','hold')}
        state={}
        for k,p in paths.items():
            with np.load(p)as z:
                t=int(np.flatnonzero(z['offer'])[0]);assert t==3
                state[k]={j:z[j].copy()for j in ('initial','q','a','front_hash','wrist_hash','phase','advance','goal','steps','prev','proposal','launch')}
        base=state['normal'];out={};prefix={}
        for k,z in state.items():
            assert np.all(z['advance'][t:t+4]==dict(normal=1.,slow=.5,hold=0.)[k])
            assert z['launch'][0]==0 and z['launch'][1]==10
            same=dict(physics=str(z['initial'])==str(base['initial']),q=np.array_equal(z['q'][:t+1],base['q'][:t+1]),
                commands=np.array_equal(z['a'][:t],base['a'][:t]),front=np.array_equal(z['front_hash'][:t+1],base['front_hash'][:t+1]),
                wrist=np.array_equal(z['wrist_hash'][:t+1],base['wrist_hash'][:t+1]),first_plan=np.array_equal(z['proposal'][0],base['proposal'][0]))
            prefix[k]=same
            dp=z['q'][t+4,:3]-z['q'][t,:3];dq=np.linalg.norm(np.diff(z['q'][t:t+5,:3],axis=0),axis=1).sum()
            out[k]=dict(millimetres=float(1000*np.linalg.norm(dp)),path_mm=float(1000*dq),command_distance=float(np.linalg.norm(z['a'][t:t+4,:3].sum(0))),
                        physical_tip_delta_mm=(1000*dp).tolist(),finger_change_mm=(1000*(z['q'][t+4,-2:]-z['q'][t,-2:])).tolist(),
                        goal=int(z['goal']),horizon=int(z['steps']),relative_to_normal_pose_mm=float(1000*np.linalg.norm(z['q'][t+4,:3]-base['q'][t+4,:3])))
        rows.append(dict(id=case['id'],case=case,hashes={k:sha(p)for k,p in paths.items()},prefix=prefix,all_equal=all(all(v.values())for v in prefix.values()),data=out))
    strict=[r for r in rows if r['all_equal']]
    summaries={}
    for k in ('normal','slow','hold'):
        sub={m:float(np.median([r['data'][k][m]for r in strict]))for m in ('millimetres','path_mm','relative_to_normal_pose_mm','command_distance')}
        ratios=[r['data'][k]['millimetres']/r['data']['normal']['millimetres']for r in strict if r['data']['normal']['millimetres']>.5]
        sub.update(ratio_subset=len(ratios),median_within_scene_ratio=float(np.median(ratios))if ratios else None)
        summaries[k]=sub
    seal(ROOT/(group+'_first_pulse.json'),dict(n=len(rows),strict=len(strict),tick=t,n_seconds=.2,summaries=summaries,rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=('calibration','final'));measure(p.parse_args().group)
