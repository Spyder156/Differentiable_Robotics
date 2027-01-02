"""Expose existing online 2048-D states on two preregistered physical trajectories."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import benchmark_runtime as runtime
import return_law as law


@jax.jit
def scored(params,paths,orientation,age,threshold,model_bias):
    # Same sequence of operations as return_law.hazard, with intermediate outputs.
    # The entire three-time reward mixer executes exactly once.
    z=law.mix(params,paths)
    a,b=z[...,1,:]-z[...,0,:],z[...,2,:]-z[...,1,:]
    valid=(jnp.sum(a*a,axis=-1)>1.e-10)&(jnp.sum(b*b,axis=-1)>1.e-10)
    turn=jnp.where(valid[...,None],law.unit(b)-law.unit(a),0.)
    direction=law.unit(orientation+params['direction'])
    projected=jnp.sqrt(law.WIDTH)*jnp.sum(direction*turn,axis=-1)+model_bias
    prior=-jnp.log(jnp.maximum(8.-age,1.))
    score=prior+2.*jnp.tanh((projected-threshold)/2.)+params['clock_bias']
    return score,z,turn,direction


def source_parity(root,head,threshold,step):
    files=sorted((root/'return_evidence/geometry_return'/f'step{step:06d}').glob('batch*/*.json'))
    tests=[]
    for file in files:
        if file.name=='update.json':
            continue
        raw=file.with_suffix('.npz')
        if not raw.is_file():
            continue
        with np.load(raw,allow_pickle=False) as d:
            n=len(d['age'])
            if not n:
                continue
            ids=np.unique(np.linspace(0,n-1,min(12,n),dtype=int))
            path=d['path'][ids];orientation=d['orientation'][ids]
            age=d['age'][ids];bias=d['bias'][ids];uniform=d['clock_uniform'][ids]
        for i,j in enumerate(ids):
            args=(head,jnp.asarray(path[i:i+1]),jnp.asarray(orientation[i:i+1]),int(age[i]),threshold,jnp.asarray(bias[i]))
            original=float(runtime._hazard(*args)[0])
            visible,_,_,_=scored(*args)
            tapped=float(visible[0])
            reference_p=float(jax.nn.sigmoid(original));tapped_p=float(jax.nn.sigmoid(tapped))
            tests.append(dict(source_case=file.stem,index=int(j),original=original,observed=tapped,
                              original_open=bool(uniform[i]<reference_p),observed_open=bool(uniform[i]<tapped_p)))
        if len(tests)>=96:
            break
    assert tests,'No authentic source hazard inputs for the instrumentation preflight.'
    maximum=max(abs(r['original']-r['observed']) for r in tests)
    choices=sum(r['original_open']!=r['observed_open'] for r in tests)
    return dict(source_only=True,samples=len(tests),max_abs_logit_difference=maximum,
                exact_logits=sum(r['original']==r['observed'] for r in tests),choice_disagreements=choices,
                source_cases=sorted({r['source_case'] for r in tests}),rows=tests)


@contextmanager
def capture(policy,case,checkpoint_sha,destination):
    destination=Path(destination)
    assert policy.arm=='geometry_return' and not policy.force_fixed_timing
    assert case['suite']=='spatial' and case['task']==0 and case['layout'] in (17,43)
    assert policy.base.name=='step002048' and policy.mixed
    destination.parent.mkdir(parents=True,exist_ok=True)
    parity_file=destination.parent/'instrumentation_parity.json'
    instrumentation_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not parity_file.exists():
        checked=source_parity(policy.root,policy.head,policy.threshold,2048)
        checked.update(checkpoint_sha256=checkpoint_sha,instrumentation_sha256=instrumentation_sha)
        tmp=parity_file.with_suffix('.partial')
        tmp.write_text(json.dumps(checked,indent=2)+'\n')
        tmp.replace(parity_file)
    checked=json.loads(parity_file.read_text())
    assert checked['checkpoint_sha256']==checkpoint_sha and checked['instrumentation_sha256']==instrumentation_sha
    exact=(checked['samples']==checked['exact_logits'] and not checked['choice_disagreements'])
    opening=[];decisions=[]
    original_prefix=policy.prefix
    original_hazard=runtime._hazard
    original_step=policy.step

    def prefix(*args):
        cached,h=original_prefix(*args)
        opening.append(dict(tick=policy.last,prefix=np.asarray(h[0,-1],dtype=np.float32).copy(),
                            cast_prefix=np.asarray(cached[0][0,-1],dtype=np.float32).copy()))
        return cached,h

    def hazard(*args):
        if exact:
            score,states,signed,direction=scored(*args)
            details=dict(signed=np.asarray(signed[0]).copy(),path=np.asarray(states[0]).copy(),
                         direction=np.asarray(direction[0]).copy())
        else:
            # Primary policy takes precedence. Preserve authentic pre-score inputs if an
            # instrumented output changes even one source logit bit.
            score=original_hazard(*args)
            details=dict(raw_path=np.asarray(args[1][0]).copy(),raw_orientation=np.asarray(args[2][0]).copy())
        decisions.append(dict(tick=policy.last,active_open=policy.launch,age=int(args[3]),
                              base_bias=float(args[5]),**details))
        return score

    def step(*args,**kwargs):
        now=len(decisions);opened=len(opening)
        action,info=original_step(*args,**kwargs)
        assert (len(decisions)>now)==info['clock_sampled']
        assert (len(opening)>opened)==info['launch']
        if info['clock_sampled']:
            decisions[-1].update(score=float(info['score']),probability=float(info['open_probability']),
                                 uniform=float(info['uniform_draw']),opened=bool(info['launch']))
        return action,info

    policy.prefix=prefix
    runtime._hazard=hazard
    policy.step=step
    try:
        yield
    finally:
        policy.step=original_step
        runtime._hazard=original_hazard
        policy.prefix=original_prefix
    assert opening and all(r['opened']==(r['uniform']<r['probability']) for r in decisions)
    def vectors(rows,key,shape):
        return np.asarray([r[key] for r in rows],dtype=np.float32).reshape((-1,)+shape)
    def column(rows,key,dtype):
        return np.asarray([r[key] for r in rows],dtype=dtype)
    archive=dict(case=json.dumps(case,sort_keys=True),checkpoint_sha256=checkpoint_sha,
                 law_tensor_sha256=law.digest(policy.head),base_sha256=policy.base_sha,
                 actual_episode_seed=policy.seed,instrumentation_sha256=instrumentation_sha,
                 instruction=policy.instruction,extra_camera_encoder_calls=0,extra_full_motor_calls=0,
                 source_threshold=policy.threshold,return_clock_bias=float(policy.head['clock_bias']),
                 parity_sha256=hashlib.sha256(parity_file.read_bytes()).hexdigest(),
                 open_tick=column(opening,'tick','i'),prefix=vectors(opening,'prefix',(law.WIDTH,)),
                 prefix_embedding_cast=vectors(opening,'cast_prefix',(law.WIDTH,)),
                 decision_tick=column(decisions,'tick','i'),active_open_tick=column(decisions,'active_open','i'),
                 age=column(decisions,'age','i'),base_opening_bias=column(decisions,'base_bias','f'),
                 score=column(decisions,'score','f'),probability=column(decisions,'probability','f'),
                 uniform=column(decisions,'uniform',np.float64),elective_open=column(decisions,'opened',bool),
                 exact_tap_qualified=exact,
                 prefix_source='Existing real opening prefix pass: latest 2048-D state conditioning the flow-noise law. Also save its contextual prefix token after casting to the motor embedding dtype. The literal ten-Euler motor independently calls the same source context function in its original execution.',
                 signed_source='Voluntary phase 2..7 inspection, signed unit outgoing minus unit incoming tangent in the causal queue-conditioned return-mixed state. Three points available together at this clock decision. No values assigned to other ticks.')
    if exact:
        archive.update(signed_turn=vectors(decisions,'signed',(law.WIDTH,)),mixed_path=vectors(decisions,'path',(3,law.WIDTH)),
                       orientation=vectors(decisions,'direction',(law.WIDTH,)))
        if decisions:
            # Readout-only check from the actual emitted vectors. No mixer is evaluated again.
            dot=np.sqrt(np.float64(law.WIDTH))*np.einsum('ij,ij->i',archive['signed_turn'].astype('d'),archive['orientation'].astype('d'))
            cpu_score=(-np.log(np.maximum(8-archive['age'],1))+2*np.tanh((dot+archive['base_opening_bias']-policy.threshold)/2)
                       +archive['return_clock_bias'])
            archive['from_vectors_max_abs_score_error']=float(np.max(abs(cpu_score-archive['score'])))
            archive['from_vectors_choice_disagreements']=int(np.sum((archive['uniform']<1/(1+np.exp(-cpu_score)))!=archive['elective_open']))
    else:
        archive.update(raw_clock_path=vectors(decisions,'raw_path',(3,law.WIDTH,)),
                       raw_orientation=vectors(decisions,'raw_orientation',(law.WIDTH,)))
    tmp=destination.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**archive)
    tmp.replace(destination)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/workspace/libero_backend_v1'))
    p.add_argument('--step',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    base=args.root/'outputs/turn'/f'step{args.step:06d}/receipt.json'
    head=args.root/'outputs/geometry_return'/f'step{args.step:06d}/law.npz'
    checked=source_parity(args.root,law.load(head),float(json.loads(base.read_text())['calibration']['threshold']),args.step)
    checked.update(device=str(jax.devices()[0]),step=args.step,source_weights_sha256=hashlib.sha256(head.read_bytes()).hexdigest(),
                   instrumentation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix('.partial')
    temp.write_text(json.dumps(checked,indent=2)+'\n')
    temp.replace(args.output)
    print('Source logits identical',checked['exact_logits'],'of',checked['samples'],'maximum difference',checked['max_abs_logit_difference'],flush=True)
