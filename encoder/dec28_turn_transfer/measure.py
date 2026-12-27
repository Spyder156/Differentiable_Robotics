"""Compare shapes of observed camera paths across distinct LIBERO instructions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def save(file, obj):
    temp = file.with_suffix('.part')
    temp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    temp.replace(file)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def export(root, target):
    target.mkdir(exist_ok=True, parents=True)
    spec = dict(source_starts=240, test_starts=40, commands=[2, 3, 4, 5],
                task_exclusion="Exclude every source trajectory sharing the query task ID and suite.",
                question="Can a turn in the unmixed camera trajectory identify a control across instructions?",
                primary="Four equally frequent cardinal translations. Compare endpoint direction, entry tangent change, internal tangent change, signed oriented plane and unsigned angle. Source examples have the same command applied for eight ticks. Task-balanced median-free mean cosine classifier. Zero-norm signatures cast zero evidence; ties share credit.",
                samples="Use last two observed prefix images for the entry tangent and real images at ticks four and eight for outgoing displacements. No action, gripper state, episode ID or instruction enters a signature. Task ID is used only to exclude matching source tasks and weight the evaluation.",
                scale="At the same physical tick four, compare camera bend with samples one, two and four ticks away. Center and underlying path fixed. FP32 and BF16 of both frozen encoders at matched retained width and original coordinate scale.",
                scope="Secondary mechanistic test on previously analyzed physical trajectories. The four-command label tests geometric encoding only. It is never an objective for the encoder or mixer.")
    path=target/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError('Existing protocol differs')
    save(path,spec)
    source=json.loads((root/'counterfactual/protocol.json').read_text())['rows']
    source=[x for x in source if x['split']=='train']
    test=json.loads((root/'precision_physical/protocol.json').read_text())['rows']
    assert len(source)==240 and len(test)==40
    with np.load(root/'runtime/projections.npz') as p:
        scales={i:np.r_[np.linalg.norm(p['basis'+str(i)],axis=0), np.tile(np.linalg.norm(p['basis'+str(i+1)],axis=0),16)] for i in (0,2)}
    for code,label,bank in [('white32','inertia32',2),('whitebf','inertiabf',2),('dino32','dino32',0),('dinobf','dinobf',0)]:
        for subset,rows in [('source',source),('test',test)]:
            displacement=[];scale_angle=[]
            for r in rows:
                with np.load(root/'precision_physical/features'/(r['key']+'.npz')) as f:
                    x=f[code]
                scale=scales[bank]
                x=((x if bank==2 else x*scale).astype(np.float16).astype(np.float32))/scale
                branches=x[4:].reshape(7,-1,544)[2:6]
                midpoint,end=branches[:,[3,7] if subset=='test' else [0,1]].transpose(1,0,2)
                incoming=np.broadcast_to(x[3]-x[2],midpoint.shape)
                displacement.append(np.stack([incoming,midpoint-x[3],end-midpoint],axis=1))
                if subset=='test':
                    z=np.concatenate((np.broadcast_to(x[3],(4,1,544)),branches),axis=1)
                    angles=[]
                    for stride in (1,2,4):
                        a,b=unit(z[:,4]-z[:,4-stride]),unit(z[:,4+stride]-z[:,4])
                        angles.append(np.rad2deg(np.arccos(np.clip((a*b).sum(-1),-1,1))))
                    scale_angle.append(angles)
            with (target/(label+'_'+subset+'.npz')).open('wb') as f:
                np.savez_compressed(f,steps=np.stack(displacement),scale_angle=np.asarray(scale_angle),
                    task=np.array([f"{r['suite']}:{r['task']}" for r in rows]),key=np.array([r['key'] for r in rows]))


def evidence(source,test):
    # Exact inner product of two oriented unit-area bivectors, with no learned projection.
    def pair(x):
        a,b,c=x[:,:,0],x[:,:,1],x[:,:,2]
        a,b,c=unit(a),unit(b),unit(c)
        return a,b,c
    a,b,c=pair(source);x,y,z=pair(test)
    def sim(q,k):
        return q.reshape(-1,544) @ k.reshape(-1,544).T
    def area(u,v,j,k):
        numerator=sim(u,j)*sim(v,k)-sim(u,k)*sim(v,j)
        norms=lambda p,q:np.sqrt(np.maximum(1-(p*q).sum(-1).clip(-1,1)**2,0)).ravel()
        prod=norms(u,v)[:,None]*norms(j,k)[None,:]
        return np.divide(numerator,prod,out=np.zeros_like(prod),where=prod>1e-4).clip(-1,1)
    aq=np.rad2deg(np.arccos((y*z).sum(-1).clip(-1,1))).ravel()
    ak=np.rad2deg(np.arccos((b*c).sum(-1).clip(-1,1))).ravel()
    return dict(direction=sim(unit(test[:,:,1]+test[:,:,2]),unit(source[:,:,1]+source[:,:,2])),
                entry_turn=sim(unit(y-x),unit(b-a)),inside_turn=sim(unit(z-y),unit(c-b)),
                entry_plane=area(x,y,a,b),inside_plane=area(y,z,b,c),inside_angle=-abs(aq[:,None]-ak[None,:]))


def score(folder):
    models={};task_order=None
    for camera in ('dino32','dinobf','inertia32','inertiabf'):
        with np.load(folder/(camera+'_source.npz')) as f: source=f['steps'];ks=f['task']
        with np.load(folder/(camera+'_test.npz')) as f: test=f['steps'];qs=f['task'];angles=f['scale_angle']
        tasks=np.unique(qs);task_order=tasks.tolist()
        result={}
        for feature,e in evidence(source,test).items():
            e=e.reshape(len(qs),4,len(ks),4)
            # Every eligible task votes equally, independent of the number of recorded starting states.
            votes=np.stack([e[:,:,ks==t,:].mean(2) for t in np.unique(ks)],axis=2)
            scores=np.stack([votes[i][:,np.unique(ks)!=t,:].mean(1) for i,t in enumerate(qs)])
            winners=np.isclose(scores,scores.max(2,keepdims=True),rtol=0,atol=1e-7)
            credit=winners.diagonal(axis1=1,axis2=2)/winners.sum(2)
            cases=credit.mean(1)
            means=np.array([cases[qs==t].mean() for t in tasks])
            ids=np.random.default_rng(78123).integers(len(tasks),size=(10000,len(tasks)))
            result[feature]=dict(mean=float(means.mean()),task_means=means.tolist(),
                                 interval=np.quantile(means[ids].mean(1),[.025,.975]).tolist(),
                                 excluded=float(cases[np.char.startswith(qs,'10:')].mean()))
        # One median per physical state, then average within each instruction.
        case=np.median(angles,axis=2)
        result['bends']={str(k):float(np.mean([case[qs==t,i].mean() for t in tasks])) for i,k in enumerate((1,2,4))}
        models[camera]=result
    save(folder/'summary.json',dict(cameras=models,tasks=task_order,random=.25,source_starts=240,test_starts=40,
                                   protocol_sha256=sha256((folder/'protocol.json').read_bytes()).hexdigest()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','score']);parser.add_argument('output',type=Path);parser.add_argument('--root',type=Path)
    args=parser.parse_args()
    if args.mode=='export':export(args.root,args.output)
    else:score(args.output)
