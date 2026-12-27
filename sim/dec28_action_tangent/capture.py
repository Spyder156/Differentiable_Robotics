"""Measure native responses to planar commands omitted from all source fitting."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image


def atomic(path, value):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=1,allow_nan=False))
    tmp.replace(path)


def register(root, hdd):
    root.mkdir(exist_ok=True,parents=True)
    roster=json.loads((hdd/'dec27_repr/design.json').read_text())['splits']['train']
    rng=np.random.default_rng(472513);donors=sorted(roster,key=lambda r:r['id']);items=[]
    tests=sorted(range(90),key=lambda n:hashlib.sha256(f'physical-tangent/{n}'.encode()).digest())[:12]
    for init in (2,24,47):
        for suite,tasks in [('10',range(10)),('90',tests)]:
            for task in tasks:
                meta=donors[rng.integers(len(donors))]
                items.append(dict(key=f'{suite}_t{task:02}_i{init:02}',suite=suite,task=task,init=init,
                                  source_file=meta['file'],history_ticks=int(rng.integers(16,49))))
    cmds=[[0,0],[.18,0],[-.18,0],[0,.18],[0,-.18]]
    for radius in (.09,.27):
        for deg in np.arange(22.5,360,45):
            theta=np.deg2rad(deg);cmds.append([float(radius*np.cos(theta)),float(radius*np.sin(theta))])
    design=dict(cases=items,commands_xy=cmds,source='240 source camera histories, seven constant controls each, endpoints at ticks four and eight. Source motion has no diagonal control or radius other than 0 and .18. Calibration on 60 wholly separate source states. No test action effects enter any deployable predictor.',
        primary='Sixteen-way goal-image command selection. Full task and all control values held out from source. Compare motor-calibrated and Euclidean camera metrics on identical observed start and desired image. Predict diagonal command effects by combining two axis-aligned image derivatives measured only on source tasks. Equal-weight test instructions. Report angular error, exact angle, radius selection, and native physical end-effector distance to chosen endpoint; all 16 choices are physically executed.',
        comparisons='Raw camera, guarded predictive and guarded temporally straightened camera; pooled source derivative vs local source neighbors. Source-validation chooses neighborhood only on the four cardinal commands. Offline same-state cardinal probes quantify linearization error that remains even with an exact local physical calibration. Five extra target-state trials are privileged and separately labeled. Uniform all-16, query-image-independent hold and direct ridge regression of observed camera change onto the issued planar action as controls.',
        limitation='Each goal is an actual endpoint image. This is short-horizon Cartesian control; rotation, vertical motion, grasp transitions and full instruction success are outside this calibration test. The fresh off-grid histories were registered after observing the earlier seven-command improvements.',
        source_holdouts='The frame filter sees RGB only; no task name, proprioception, other candidate images or latent reference from the test state reaches a deployable method.',preregistered_before_outcomes=True)
    plan=root/'protocol.json'
    if plan.exists() and json.loads(plan.read_text())!=design:raise ValueError('Changed registered plan')
    needed={r['source_file'] for r in items};actions={}
    with tarfile.open(hdd/'dec28_straight/episodes.tar') as f:
        for m in f:
            name=Path(m.name).name
            if name in needed:
                with np.load(io.BytesIO(f.extractfile(m).read())) as q:actions[name]=q['a']
    assert len(actions)==len(needed)
    np.savez_compressed(root/'source_prefixes.npz',**{r['key']:actions[r['source_file']][:r['history_ticks']] for r in items})
    atomic(plan,design)


def acquire(root, server):
    from sim_client import Sim
    design=json.loads((root/'protocol.json').read_text());out=root/'scenes';out.mkdir(exist_ok=True)
    controls=np.zeros((len(design['commands_xy']),7),np.float32);controls[:,:2]=design['commands_xy'];controls[:,-1]=-1.
    sim=Sim(port=21810,server=str(server),log=str(root/'simulator.log'))
    def rgb(obs):return np.asarray(Image.fromarray(obs['img']).resize((224,224),Image.Resampling.BICUBIC))
    try:
        with np.load(root/'source_prefixes.npz') as src:
            for r in design['cases']:
                path=out/(r['key']+'.npz')
                if path.exists():continue
                prefix=list(src[r['key']])+[controls[0]]*4;images=[];states=[];ref=None
                for action in controls:
                    obs=sim.fresh_reset(r['suite'],r['task'],r['init']);start=sim.fingerprint()
                    name=obs['task']
                    for a in prefix:obs=sim.step(a)
                    fingerprint=sim.fingerprint();image=rgb(obs);q=obs['state'].copy()
                    if ref is None:ref=(start,fingerprint,image,q)
                    if (start,fingerprint)!=ref[:2] or not np.array_equal(ref[2],image) or not np.array_equal(ref[3],q):
                        raise ValueError('Changed same-action origin '+r['key'])
                    future=[];measured=[]
                    for t in range(8):
                        obs=sim.step(action)
                        if t in (3,7):future.append(rgb(obs));measured.append(obs['state'])
                    images.append(future);states.append(measured)
                tmp=path.with_suffix('.part')
                with tmp.open('wb') as f:
                    np.savez_compressed(f,start=ref[0],fork=ref[1],rgb=ref[2],q=ref[3],images=np.array(images),
                                        state=np.array(states),actions=controls,instruction=name)
                tmp.replace(path);print('measured',r['key'],flush=True)
    finally:sim.close()
    atomic(root/'capture.complete',dict(cases=len(design['cases']),branches=len(controls)*len(design['cases'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','acquire']);p.add_argument('root',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args();(register if a.mode=='register' else acquire)(a.root,a.source)
