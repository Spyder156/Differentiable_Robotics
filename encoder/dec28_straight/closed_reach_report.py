"""Score sealed real-camera trajectories with paired instruction-level uncertainty."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,obj):
    t=p.with_suffix('.part');t.write_text(json.dumps(obj,indent=1,allow_nan=False));t.replace(p)


def score(file,case,goal,plan):
    A=plan['arms'];indices=np.array(case['goals'][goal])
    with np.load(file,allow_pickle=False) as f:
        assert f['arms'].tolist()==A and np.array_equal(f['reference_cmd'],indices)
        q=f['q'].astype(float);ref=f['reference_q'].astype(float);x=f['q_start'];u=f['choices'];fp=f['fingerprints'].tolist()
        assert q.shape==(6,32,8) and ref.shape==(32,8) and np.isfinite(q).all()
        assert all(i==[f['initial'].item(),f['fork'].item()] for i in fp)
        assert np.array_equal(q[-1],ref) and np.array_equal(f['rgb'][-1],f['reference_images'])
        assert np.array_equal(f['rgb_target'],f['rgb'][-1,-1])
        assert np.array_equal(u[-1],indices) and np.all(u[-2]==0) and np.array_equal(u[2:4],f['open_plans'])
        for c,o in [(0,2),(1,3)]:
            assert u[c,0]==u[o,0] and np.array_equal(q[c,:8],q[o,:8]) and np.array_equal(f['rgb'][c,0],f['rgb'][o,0])
        actual=np.concatenate([np.broadcast_to(x,(6,1,8)),q],axis=1)
        delta=(actual[:,:,:3]-ref[-1,:3])*1000
        errors=np.linalg.norm(delta,axis=-1)
        rows=[]
        for i,name in enumerate(A):
            e=errors[i];rows.append(dict(arm=name,case=case['key'],suite=case['suite'],task=case['suite']+'_'+str(case['task']),init=case['init'],goal=goal,
                mean_tick_error_mm=float(e[1:].mean()),initial_mm=float(e[0]),final_mm=float(e[-1]),
                planar_final_mm=float(np.linalg.norm(delta[i,-1,:2])),vertical_final_mm=float(abs(delta[i,-1,2])),
                progress_mm=float(e[0]-e[-1]),within3=float(e[-1]<=3),within10=float(e[-1]<=10),
                closer_than_start=float(e[-1]<e[0]),nonhold=float((u[i]!=0).mean()),
                changed_vs_open=float(np.mean(u[i,1:]!=u[[2,3][i%2],1:])) if i in [0,1] else 0.,
                commands=u[i].tolist(),error_by_tick=e.tolist()))
        return rows,json.loads(str(f['camera'])),str(f['instruction'])


def task_estimate(rows,measure):
    tasks=sorted({r['task'] for r in rows});v=np.array([np.mean([r[measure] for r in rows if r['task']==t],axis=0) for t in tasks])
    return tasks,v


def estimate(x):
    rng=np.random.default_rng(594821);draw=rng.integers(len(x),size=(10000,len(x)))
    avg=x[draw].mean(1)
    return dict(mean=np.mean(x,0).tolist(),interval=np.quantile(avg,[.025,.975],axis=0).tolist(),per_task=x.tolist())


def run(root):
    out=root/'closed_reach';plan=json.loads((out/'protocol.json').read_text());A=plan['arms'];rows=[];files={};names={};runtime=None
    for case in plan['cases']:
        for g in range(4):
            p=out/'scenes'/(case['key']+f'_g{g}.npz');data,meta,n=score(p,case,g,plan)
            assert runtime is None or runtime==meta
            runtime=meta;rows.extend(data);files[p.name]=sha(p);names[case['suite']+'_'+str(case['task'])]=n
    assert len(rows)==1056 and len(files)==176 and len(names)==22
    write(out/'native_lock.json',dict(files=files,protocol=sha(out/'protocol.json'),bank=sha(out/'bank.npz'),camera=runtime,source_camera_states=240,source_native_paths_used=1200,calibration_camera_states=60,calibration_native_paths_used=300,reference_actions_native=176,policy_trajectories=len(rows),
         first_block_open_feedback_equal_native_and_rgb=True,every_reference_exact=True,all_root_fingerprints_equal=True,native_actions=len(rows)*32+len(files)*32))
    write(out/'trajectories.json',rows)
    with (out/'trajectory_scores.csv').open('w',newline='') as f:
        cols=list(rows[0]);writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)
    groups={'all':rows}
    for suite in ('10','90'):groups['suite'+suite]=[r for r in rows if r['suite']==suite]
    for g in range(4):groups['goal'+str(g)]=[r for r in rows if r['goal']==g]
    measures=['final_mm','progress_mm','mean_tick_error_mm','planar_final_mm','vertical_final_mm','within3','within10','closer_than_start','nonhold','changed_vs_open','initial_mm','error_by_tick']
    stats={};diff={}
    pairs=[('inertia_feedback','dino_feedback'),('inertia_open','dino_open'),('inertia_feedback','inertia_open'),('dino_feedback','dino_open'),('inertia_feedback','hold'),('dino_feedback','hold'),('inertia_open','hold'),('dino_open','hold')]
    for group,ss in groups.items():
        stats[group]={};diff[group]={}
        for arm in A:
            subset=[r for r in ss if r['arm']==arm];stats[group][arm]={m:estimate(task_estimate(subset,m)[1]) for m in measures}
        for a,b in pairs:
            diff[group][a+'__minus__'+b]={}
            for m in ['final_mm','mean_tick_error_mm','within3','within10','closer_than_start','error_by_tick']:
                v=np.array(stats[group][a][m]['per_task'])-stats[group][b][m]['per_task'];diff[group][a+'__minus__'+b][m]=estimate(v)
    write(out/'results.json',dict(native_lock=sha(out/'native_lock.json'),stats=stats,paired=diff,instructions=names,
            band_labels=['small + small','large + large','small + large','large + small'],instructions_sorted=sorted(names),independent_units=22))
    for arm in A:print(arm,stats['all'][arm]['final_mm']['mean'],stats['all'][arm]['within10']['mean'])
    print('paired',diff['all']['inertia_feedback__minus__dino_feedback']['final_mm'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

