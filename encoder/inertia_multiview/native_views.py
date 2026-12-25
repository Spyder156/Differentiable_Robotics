"""Freeze physical readouts, replay exact prior cohorts, and acquire new native forks."""
from itertools import product
import json
import numpy as np
import torch
from camera import DATA,ROOT,digest,shifted
from encode_views import FrozenCameras
from train_views import save_json,now
from physical_events import resize
from sim_client import Sim
from physical_score import TIMES,DIRECTIONS,classifier,assess,feature_scene
from readouts import Source
from metric_train import MetricSource,TokenPCA
from grasp_state import Features

STATE=DATA/'inertia_state'
METRIC=DATA/'inertia_metric'
OUT=ROOT/'physical'


def new_scenes():
    spec=json.loads((STATE/'physical/plan.json').read_text())
    dest=OUT/'fresh_episodes';dest.mkdir(exist_ok=True)
    engine=Sim(port=17739,server=str(STATE/'code/sim_server.py'),log=str(OUT/'server.log'))
    try:
        for suite,task,init in product(spec['suites'],[1,7],[18,46]):
            path=dest/f'fresh_{suite}_{task}_{init}.npz'
            if path.exists():continue
            reference=None;record={}
            for arm,command in spec['action'].items():
                initial=engine.fresh_reset(suite,task,init);first=engine.fingerprint()
                hist=[resize(initial['img'])];q=[initial['state']]
                for _ in range(spec['prefix_hold_steps']):
                    obs=engine.step(spec['action']['hold']);hist.append(resize(obs['img']));q.append(obs['state'])
                fork=engine.fingerprint();hist=np.stack(hist);q=np.stack(q)
                if reference is None:
                    reference=(first,fork,hist,q);record.update(history=hist,history_q=q,initial_fingerprint=first,fork_fingerprint=fork)
                if (first!=reference[0] or fork!=reference[1] or not np.array_equal(hist,reference[2]) or not np.array_equal(q,reference[3])):
                    raise RuntimeError(f'Fork changed in {suite}/{task}/{init}/{arm}')
                frames=[];states=[]
                for _ in range(spec['branch_steps']):
                    obs=engine.step(command);frames.append(resize(obs['img']));states.append(obs['state'])
                record[arm]=np.stack(frames);record[arm+'_q']=np.stack(states)
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:np.savez_compressed(f,**record)
            tmp.replace(path);print('fresh matched native scene',path.stem,flush=True)
    finally:engine.close()
    return sorted(dest.glob('*.npz'))


def score_scene(path,cameras,previous):
    rows,physical=feature_scene(path,*previous)
    with np.load(path) as rec:
        base=rec['history'][-1]
        arms=[rec[k] for k in ('hold','close','translate')]
        arms += [np.stack([shifted(frame,*direction) for frame in arms[0]]) for direction in DIRECTIONS]
        frames=np.concatenate(([base],*arms))
    z=cameras(frames).astype(np.float32)
    n=len(arms[0]);idx=np.array(TIMES)-1
    for i,name in enumerate(cameras.models):
        y=z[i,1:].reshape(7,n,-1)[:,idx]
        obstacle=np.linalg.norm(y[1:3]-y[0],axis=-1)
        nuisance=np.linalg.norm(y[3:]-y[0],axis=-1)
        rows[name]=dict(delta=y-z[i,0],event=obstacle,noise=nuisance,impulse=nuisance)
    _,suite,task,_=path.stem.split('_')
    return dict(key=path.stem,task=f'{suite}_{task}',rows=rows,physical=physical)


def summarize(report):
    truth=np.array([0,1,2,0,0,0,0]);scenes=report['scenes'];tasks=np.array([r['task'] for r in scenes])
    names=['original192','raw_dino','inertia_v1c','metric','pca192','single','synchronized','shuffled'];by={};out={}
    for name in names:
        labels=[name] if name in report['methods'] else [f'{name}_s{s}' for s in (11,22,33)]
        ratios=np.mean([[r['methods'][key]['ratio'] for r in scenes] for key in labels],axis=0)[:,:,-1]
        ok=np.mean([np.array([r['methods'][key]['class_pred'] for r in scenes])==truth for key in labels],axis=0)
        recalls=np.stack([ok[:,truth==i].mean(1) for i in range(3)],1)
        by[name]=np.stack([np.r_[np.median(ratios[tasks==k],axis=0),recalls[tasks==k].mean()] for k in sorted(set(tasks))])
        out[name]=dict(median_tick8_ratio=np.median(ratios,axis=0).tolist(),balanced=float(recalls.mean()),class_recalls=recalls.mean(0).tolist())
    paired={};rng=np.random.default_rng(61325)
    for name in names:
        if name=='synchronized':continue
        d=by['synchronized']-by[name];boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
        paired[name]=dict(macro=d.mean(0).tolist(),cluster95=np.percentile(boot,[2.5,97.5],axis=0).T.tolist())
    return dict(scenes=len(scenes),task_clusters=len(set(tasks)),measures=['jaw/1px','end-effector/1px','balanced accuracy'],table=out,synchronized_minus=paired)


def main():
    OUT.mkdir(exist_ok=True);cameras=FrozenCameras()
    projector=TokenPCA(METRIC/'compression.pt')
    previous=DATA/'inertia_relations'
    sources={'raw_dino':Source(previous,'raw_dino'),'inertia_v1c':Source(previous,'inertia_v1c')}
    sources.update({name:MetricSource(METRIC,name,projector) for name in ['metric','pca192']})
    models={'raw':Features().cuda().eval(),'inertia':Features(DATA/'encoder_v1c/encoder_v1c_step6000.pt').cuda().eval()}
    native_refs=(previous,projector,models,sources)
    old=STATE/'physical/episodes'
    calibration=[score_scene(p,cameras,native_refs) for p in sorted(old.glob('calibration_*.npz'))]
    assert len(calibration)==16
    locked={};tools={}
    for name in calibration[0]['rows']:
        mu,w=classifier([row['rows'][name] for row in calibration]);tools[name]=(mu,w)
        path=OUT/f'{name}.npz';np.savez(path,mean=mu,weight=w);locked[name]=digest(path)
    save_json(OUT/'readout_freeze.json',dict(utc=now(),encoders=digest(ROOT/'freeze.json'),readouts=locked,calibration=[r['key'] for r in calibration]))
    sets={'previous':sorted(old.glob('test_*.npz')),'previous_replication':sorted((METRIC/'physical/fresh/episodes').glob('*.npz')),'fresh':new_scenes()}
    for label,paths in sets.items():
        if len(paths)!=16:raise ValueError(f'Incomplete {label} native cohort')
        report=assess([score_scene(p,cameras,native_refs) for p in paths],tools,label)
        save_json(OUT/f'{label}_report.json',report)
        save_json(OUT/f'{label}_summary.json',summarize(report))
        print('finished native outcome',label,flush=True)
    save_json(OUT/'complete.json',dict(utc=now(),fresh={p.name:digest(p) for p in sets['fresh']},report={k:digest(OUT/f'{k}_report.json') for k in sets}))


if __name__=='__main__':main()

