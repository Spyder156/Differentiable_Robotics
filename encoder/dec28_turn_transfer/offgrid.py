"""Test whether signed visual turns predict unpracticed motor bearings."""
import argparse
import json
from pathlib import Path

import numpy as np

from measure import evidence, save, unit


def register(folder):
    spec=dict(source="240 cardinal calibration states, equal source instruction weight, no new fitting. Use FP32 at matched original 544 retained coordinates. Calibrating labels only measure what the frozen camera already carries.",
              test="The 66 new states from 22 previously excluded task IDs and instructions, 16 physical directions/amplitudes each. All four on-axis calibration actions at each test state are excluded from this readout.",
              primary="For a measured trajectory at ticks 0,4,8, find its mean signed oriented-plane similarity to source trajectories for each of the four cardinal commands. Subtract negative from positive affinity on each axis. Normalize this two-vector and read its bearing. Test eight-way nearest bearing, plus circular error and projected cosine. A zero preference gets expected chance. No amplitude, target pixel information from other actions or motor labels may enter inference.",
              controls="Endpoint displacement direction, normalized tangent change, and unsigned angle at the same sampling and cadence. Same algebraic readout, no validation or test tuning, for both frozen cameras. Exclude source instructions overlapping test. Report every comparator and task-paired intervals.",
              scope="A retrospective diagnostic on each individual observed trajectory, prospectively specified for the new bearings. It does not act on the new states. Previous four-cardinal experiment and original precision studies already known. It does not measure unseen object-event or boundary transfer.")
    f=folder/'offgrid_protocol.json'
    if f.is_file() and json.loads(f.read_text())!=spec:raise ValueError('Protocol changed')
    save(f,spec)


def export(root):
    dest=root/'turn_transfer'
    cfg=json.loads((root.parent/'dec28_clock/continuous/protocol.json').read_text())
    rows=cfg['cases'];targets=np.array(cfg['commands_xy'][5:])
    assert len(rows)==66 and targets.shape==(16,2)
    with np.load(root/'runtime/projections.npz') as f:
        norms={name:np.r_[np.linalg.norm(f['basis'+str(i)],axis=0),np.tile(np.linalg.norm(f['basis'+str(i+1)],axis=0),16)] for name,i in [('dino',0),('inertia',2)]}
    for camera,k in [('inertia','inertia32'),('dino','dino32')]:
        arr=[]
        for r in rows:
            with np.load(root/'offgrid/features'/(r['key']+'.npz')) as f:z=f[camera].astype(np.float32)/norms[camera]
            mid,end=z[1:].reshape(21,2,544)[5:].transpose(1,0,2)
            arr.append(np.stack([np.zeros_like(mid),mid-z[0],end-mid],axis=1))
        with (dest/(k+'_offgrid.npz')).open('wb') as f:
            np.savez_compressed(f,steps=np.stack(arr),bearing=unit(targets),task=[f"{r['suite']}:{r['task']}" for r in rows],key=[r['key'] for r in rows])


def score(folder):
    methods=('direction','inside_turn','inside_plane','inside_angle')
    models={};bytask={}
    for k in ('inertia32','dino32'):
        with np.load(folder/(k+'_source.npz')) as f:src=f['steps'];ks=f['task']
        with np.load(folder/(k+'_offgrid.npz')) as f:query=f['steps'];qs=f['task'];target=f['bearing']
        assert not set(ks)&set(qs)
        assert np.allclose(target[:8],target[8:])
        tasks=np.unique(qs)
        out={};bytask[k]={}
        for name,e in evidence(src,query).items():
            if name not in methods:continue
            e=e.reshape(66,16,len(ks),4)
            affinity=np.stack([e[:,:,ks==t].mean(2) for t in np.unique(ks)]).mean(0)
            residual=np.stack([affinity[:,:,0]-affinity[:,:,1],affinity[:,:,2]-affinity[:,:,3]],axis=-1)
            pred=unit(residual)
            dots=pred@target[:8].T
            winners=np.isclose(dots,dots.max(-1,keepdims=True),rtol=0,atol=1e-7)
            correct=winners[:,np.arange(16),np.arange(16)%8]/winners.sum(-1)
            cosine=(pred*target).sum(-1).clip(-1,1)
            values={}
            for metric,a in [('exact',correct),('angular_error_degrees',np.rad2deg(np.arccos(cosine))),('cosine',cosine)]:
                x=np.array([a[qs==t].mean() for t in tasks]);draw=np.random.default_rng(5471).integers(len(x),size=(12000,len(x)))
                values[metric]=dict(mean=float(x.mean()),small=float(a[:,:8].mean()),large=float(a[:,8:].mean()),
                                    task_means=x.tolist(),task_interval=np.quantile(x[draw].mean(1),[.025,.975]).tolist())
            bytask[k][name]=np.array(values['exact']['task_means'])
            out[name]=values
        models[k]=out
    pairs={}
    for kind in methods:
        x=bytask['inertia32'][kind]-bytask['dino32'][kind]
        pairs[kind]=dict(mean=float(x.mean()),task_interval=np.quantile(x[draw].mean(1),[.025,.975]).tolist())
    save(folder/'offgrid_summary.json',dict(models=models,inertia_minus_dino=pairs,starts=66,task_ids=tasks.tolist(),observed_trials=1056,chance=0.125))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','export','score'));p.add_argument('folder',type=Path);a=p.parse_args()
    {'register':register,'export':export,'score':score}[a.mode](a.folder)
