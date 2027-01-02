"""On-policy terminal-only Monte Carlo updates with an immutable full-size flow executor."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from benchmark_runtime import NativePolicy
from enroll import enroll
from native_env import terminal, signature
from paired_env import start, WithheldReset
from package import publish
from pilot_data import digest, write
import return_law as law


RUNGS=(128,512,2048)
GROUP_SIZE=20
BATCH=16
LR=3e-4


def arrays(destination, **values):
    tmp=destination.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(destination)


def snapshot_state(path, state):
    arrays(path,**{f'a{i}':np.asarray(v) for i,v in enumerate(jax.tree.leaves(state))})


def load_state(path, template):
    leaves,structure=jax.tree.flatten(template)
    with np.load(path,allow_pickle=False) as d:
        assert len(leaves)==len(d.files)
        restored=[jnp.asarray(d[f'a{i}']) for i in range(len(leaves))]
    for a,b in zip(restored,leaves):assert a.shape==b.shape and a.dtype==b.dtype
    return jax.tree.unflatten(structure,restored)


def when_collected(env, policy, row, folder, behavior):
    case=row['id']; receipt=folder/(case+'.json'); sensors=folder/(case+'.npz'); public=folder/(case+'.summary.npz')
    missing=folder/'withheld'/(case+'.json')
    if missing.is_file():
        r=json.loads(missing.read_text())
        assert r['case']==row and r['behavior']==behavior and r['model']==policy.base_sha
        return r
    if receipt.exists():
        r=json.loads(receipt.read_text());assert r['behavior']==behavior and r['model']==policy.base_sha
        assert r['raw_sha256']==digest(sensors) and r['compact_sha256']==digest(public) and r['case']==row
        return r
    reset_time=time.monotonic()
    try:
        obs=env.fresh_reset(row['suite'],row['task'],row['layout'])
    except WithheldReset as exc:
        evidence=Path(str(exc))
        r=dict(case=row,behavior=behavior,model=policy.base_sha,goal=None,steps=0,draws=0,choices=0,
               reason='No observation delivered after eight complete official reset replicas.',
               reset_seconds=time.monotonic()-reset_time,raster_report=str(evidence.relative_to(policy.root)),
               raster_report_sha256=digest(evidence))
        write(missing,r)
        return r
    reset_time=time.monotonic()-reset_time
    assert obs['max_steps']==row['horizon'] and row['layout']<obs['n_init']
    reset_metrics=obs['scene'].copy()
    assert reset_metrics['matched_initial_sha256']
    initial=signature(env,obs);name=obs['task'];policy.reset(name,row['noise']);policy.record=True
    previous=np.zeros(7,'f'); actions=[]; robot=[]; photos=[]; photo_ticks=[]; plan=[]; phase=[]
    inference_seconds=0.;physics_seconds=0.
    for t in range(row['horizon']):
        if obs.get('done',False):break
        robot.append(np.asarray(obs['state']).copy())
        if t%32==0:
            photos.append(np.stack((obs['img'][::4,::4],obs['wrist'][::4,::4])));photo_ticks.append(t)
        started=time.monotonic();command,logs=policy.step(obs['img'],obs['wrist'],obs['state'],previous,t);inference_seconds+=time.monotonic()-started
        if logs['launch']:plan.append(logs['plan']);phase.append(t)
        np.testing.assert_array_equal(command,plan[-1][logs['age']])
        previous=np.clip(command,-1,1);actions.append(previous.copy())
        started=time.monotonic();obs=env.step(previous);physics_seconds+=time.monotonic()-started
    outcome=terminal(env,obs);n=len(actions);draws=policy.draws;choices=policy.choices
    assert [d[0] for d in draws]==phase and n>0
    assert bool(outcome['goal']) or n==row['horizon']
    for k in range(n//10):
        issued=[t-10*k for t in phase if 10*k<=t<10*(k+1)]
        assert issued[0]==0 and len(issued)==2 and 2<=issued[1]<=8
        if not policy.mixed:assert issued[1]==5
    for tick,parent,age,*_ in choices:
        assert tick>parent>=0 and age in range(2,8) and parent==max(t for t in phase if t<tick)
    h=np.stack([d[1] for d in draws]);noise=np.stack([d[2] for d in draws]);logp=np.array([d[3] for d in draws],np.float32)
    paths=np.stack([v[3] for v in choices]) if choices else np.empty((0,3,law.WIDTH),'f')
    orient=np.stack([v[4] for v in choices]) if choices else np.empty((0,law.WIDTH),'f')
    common=dict(open=np.array(phase,'i'),logp_noise=logp,choice_tick=np.array([v[0] for v in choices],'i'),
                choice_chunk=np.array([v[1] for v in choices],'i'),age=np.array([v[2] for v in choices],'i'),
                answer=np.array([v[6] for v in choices],bool),logp_choice=np.array([v[7] for v in choices],'f'),
                clock_logit=np.array([v[8] for v in choices],'f'),clock_probability=np.array([v[9] for v in choices],'f'),
                clock_uniform=np.array([v[10] for v in choices],np.float64),
                gaussian_kl_vs_standard=np.array([v[4] for v in draws],'f'))
    np.testing.assert_array_equal(common['answer'],common['clock_uniform']<common['clock_probability'])
    chunk_logp=logp.astype(np.float64).copy()
    np.add.at(chunk_logp,np.searchsorted(phase,common['choice_chunk']),common['logp_choice'])
    np.testing.assert_allclose(chunk_logp.sum(),logp.sum(dtype=np.float64)+common['logp_choice'].sum(dtype=np.float64),atol=1.e-8)
    common.update(chunk_logp=chunk_logp,played_controls_per_chunk=np.diff(np.r_[phase,n]))
    arrays(sensors,history=h,noise=noise,path=paths,orientation=orient,bias=np.array([v[5] for v in choices],'f'),**common)
    arrays(public,a=actions,q=robot,plans=plan,photos=photos,photo_ticks=photo_ticks,**common)
    r=dict(case=row,instruction=name,initial=initial,reset_metrics=reset_metrics,
           final=signature(env,obs),goal=bool(outcome['goal']),steps=n,
           raw_sha256=digest(sensors),compact_sha256=digest(public),behavior=behavior,model=policy.base_sha,
           draws=len(draws),choices=len(choices),survivals=sum(not v[6] for v in choices),
           reset_seconds=reset_time,synchronized_policy_wall_seconds=inference_seconds,physics_step_seconds=physics_seconds,
           additional_unapplied_parity_forwards=policy.qa_evaluations,unapplied_parity_seconds=policy.qa_seconds,
           summed_noise_log_prob=float(logp.sum(dtype=np.float64)),summed_timing_log_prob=float(common['logp_choice'].sum(dtype=np.float64)),
           whole_episode_score_loss=float(-(1 if outcome['goal'] else -1)*chunk_logp.sum()/law.RETURN_SCALE),
           elective_open=sum(v[6] for v in choices),partial_block_length=n%10,
           mean_gaussian_kl_vs_standard=float(np.mean(common['gaussian_kl_vs_standard'])),
           final_observed_survivals=sum(v[1]==phase[-1] and not v[6] for v in choices),
           official_clauses=outcome['clauses'],official_flags=outcome['flags'])
    write(receipt,r);return r


def make_grad(fn):
    @jax.jit
    def accumulate(params,running,args,weights):
        def objective(p):
            lp=fn(p,*args)
            return -(lp*weights).sum()/(law.RETURN_SCALE*GROUP_SIZE),lp
        (_,lp),grad=jax.value_and_grad(objective,has_aux=True)(params)
        return jax.tree.map(jnp.add,running,grad),lp
    return accumulate


noise_grad=make_grad(law.gaussian_log_prob)
clock_grad=make_grad(law.bernoulli_log_prob)


def add_terms(head, running, fn, features, expected, reward):
    def score(batch_size):
        summed=running;max_error=0.
        for first in range(0,len(expected),batch_size):
            n=min(batch_size,len(expected)-first)
            values=[]
            for x in features:
                part=x[first:first+n]
                values.append(jnp.asarray(np.pad(part,[(0,batch_size-n)]+[(0,0)]*(part.ndim-1))))
            weights=np.zeros(batch_size,'f');weights[:n]=reward
            summed,observed=fn(head,summed,tuple(values),weights)
            obtained=np.asarray(observed)[:n]
            max_error=max(max_error,float(np.max(np.abs(obtained-expected[first:first+n]))))
        return summed,max_error
    summed,batched_error=score(BATCH)
    error=batched_error
    if batched_error>=.004:
        # Single physical actions/choices were sampled with a leading dimension of one.
        # Some CUDA matrix products select a different accumulation method at batch 16.
        # Recompute the entire case from its unmodified incoming gradient accumulator.
        summed,error=score(1)
    assert error<.004, ('Historical likelihood drift',error,batched_error)
    return summed,error,batched_error


def update(policy,opt,opt_state,group,folder):
    withheld=[row['id'] for row in group if (folder/'withheld'/(row['id']+'.json')).is_file()]
    if withheld:
        write(folder.parent/'eligibility_review.json',dict(withheld=withheld,registered_cases=[r['id'] for r in group],
              observed_episodes=len(group)-len(withheld),registered_denominator=GROUP_SIZE,
              motor=policy.base_sha,behavior=law.digest(policy.head),optimizer_applied=False,
              reason='All remaining cases in this batch were collected on the unchanged behavior. Joint eligibility decision required before updating either compared learner.'))
        raise RuntimeError('A registered source batch needs common-eligibility review before an optimizer step.')
    head=policy.head;before=law.digest(head);motor_grad=jax.tree.map(jnp.zeros_like,head)
    duration_grad=jax.tree.map(jnp.zeros_like,head)
    source=[];max_noise=0.;max_clock=0.;fallback=[]
    for row in group:
        r=json.loads((folder/(row['id']+'.json')).read_text());assert r['behavior']==before and r['model']==policy.base_sha
        reward=1. if r['goal'] else -1.
        with np.load(folder/(row['id']+'.npz'),allow_pickle=False) as d:
            motor_grad,err,batched=add_terms(head,motor_grad,noise_grad,[d['history'],d['noise']],d['logp_noise'],reward)
            max_noise=max(max_noise,err)
            if batched>=.004:fallback.append(dict(id=row['id'],route='noise',batched_error=batched,singleton_error=err))
            n=len(d['age'])
            if n:
                assert policy.mixed
                args=[d['path'],d['orientation'],d['age'],np.full(n,policy.threshold,'f'),d['bias'],d['answer']]
                duration_grad,err,batched=add_terms(head,duration_grad,clock_grad,args,d['logp_choice'],reward);max_clock=max(max_clock,err)
                if batched>=.004:fallback.append(dict(id=row['id'],route='duration',batched_error=batched,singleton_error=err))
        source.append(r)
    grads=jax.tree.map(jnp.add,motor_grad,duration_grad)
    route_norms={name:{k:float(jnp.linalg.norm(v)) for k,v in tree.items()}
                 for name,tree in [('sampled_motor_noise',motor_grad),('sampled_duration',duration_grad)]}
    norms={k:float(jnp.linalg.norm(v)) for k,v in grads.items()}
    assert np.isfinite(list(norms.values())).all() and norms['noise']>0
    changes,new_state=opt.update(grads,opt_state,head)
    next_head=optax.apply_updates(head,changes);jax.block_until_ready(next_head)
    assert law.digest(next_head)!=before
    stats=dict(before=before,after=law.digest(next_head),behavior_motor=policy.base_sha,
               gradient_norms=norms,gradient_route_norms=route_norms,step_norms={k:float(jnp.linalg.norm(v)) for k,v in changes.items()},
               max_replayed_gaussian_logp_error=max_noise,max_replayed_bernoulli_logp_error=max_clock,
               singleton_replay_fallbacks=fallback,
               episodes=len(group),goals=sum(r['goal'] for r in source),applied_controls=sum(r['steps'] for r in source),
               synchronized_policy_wall_seconds=sum(r['synchronized_policy_wall_seconds'] for r in source),
               physics_step_seconds=sum(r['physics_step_seconds'] for r in source),
               issued_chunks=sum(r['draws'] for r in source),timing_decisions=sum(r['choices'] for r in source),
               source_cases=[r['case']['id'] for r in source],episode_rewards=[1 if r['goal'] else -1 for r in source],
               whole_episode_losses=[r['whole_episode_score_loss'] for r in source],batch_loss=float(np.mean([r['whole_episode_score_loss'] for r in source])),
               per_event_coefficient_absolute=1/(law.RETURN_SCALE*GROUP_SIZE),
               duration_multiplier=False,motor_parameters_updated=0)
    return next_head,new_state,stats


def run(root,arm,rung,port):
    lease_started=float(os.environ.get('SOURCE_EXCLUSIVE_START',time.monotonic()))
    rix=RUNGS.index(rung);out=root/'outputs'/arm/f'step{rung:06d}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'receipt.json').is_file():return
    evidence=root/'return_evidence'/arm/f'step{rung:06d}';evidence.mkdir(parents=True,exist_ok=True)
    groups=enroll(root/'registry')[str(rung)]
    assert [len(g) for g in groups]==[GROUP_SIZE,GROUP_SIZE]
    source_plan=root/'return_evidence/source_plan.json'
    if source_plan.exists():assert json.loads(source_plan.read_text())==enroll(root/'registry')
    else:write(source_plan,enroll(root/'registry'))
    base=root/'outputs'/('turn' if arm=='geometry_return' else 'stock')/f'step{rung:06d}'
    before_load=time.monotonic();head=law.initial();opt=optax.adam(LR)
    opt_state=opt.init(head)
    if rix:
        prev=root/'outputs'/arm/f'step{RUNGS[rix-1]:06d}'
        prevrec=json.loads((prev/'receipt.json').read_text());head=law.load(prev/'law.npz')
        assert law.digest(head)==prevrec['law_sha256']
        opt_state=load_state(prev/'return_optimizer.npz',opt_state)
    policy=NativePolicy.from_motor(root,arm,base,head);load_seconds=time.monotonic()-before_load
    if rix==0:policy.parity_file=evidence/'ten_euler_parity.json'
    env=start(port);summaries=[]
    try:
        env.fresh_reset('spatial',0,21)
        for i,group in enumerate(groups):
            folder=evidence/f'batch{i}';folder.mkdir(exist_ok=True);summary=folder/'update.json'
            if summary.exists():
                historic=json.loads(summary.read_text());assert historic['before']==law.digest(policy.head) and historic['behavior_motor']==policy.base_sha
                policy.head=law.load(folder/'after.npz');assert law.digest(policy.head)==historic['after']
                opt_state=load_state(folder/'optimizer.npz',opt_state);summaries.append(historic);continue
            retained=[]
            for row in group:
                prior=folder/(row['id']+'.json')
                if prior.is_file():retained.append(json.loads(prior.read_text()))
            retained_active=sum(r['reset_seconds']+r['synchronized_policy_wall_seconds']+r['physics_step_seconds'] for r in retained)
            bh=law.digest(policy.head);since=time.monotonic()
            for j,row in enumerate(group):
                r=when_collected(env,policy,row,folder,bh)
                print('Source',arm,rung,i,j+1,row['id'],r['goal'],r['draws'],flush=True)
            collect_seconds=time.monotonic()-since;since=time.monotonic()
            policy.head,opt_state,stats=update(policy,opt,opt_state,group,folder)
            stats.update(source_collection_wall_seconds=collect_seconds+retained_active,update_wall_seconds=time.monotonic()-since,
                         retained_source_cases=len(retained),retained_measured_active_seconds=retained_active,
                         optimizer='Adam',learning_rate=LR,baseline_value=0.,behavior_version=f'{arm}-{rung}-{i}')
            law.save(folder/'after.npz',policy.head);snapshot_state(folder/'optimizer.npz',opt_state)
            write(summary,stats);summaries.append(stats)
    finally:env.close()
    hs=law.save(out/'law.npz',policy.head);snapshot_state(out/'return_optimizer.npz',opt_state)
    completed=[json.loads(p.read_text()) for p in (evidence/'attempts').glob('*.finished.json')]
    previously_metered=sum(r['exclusive_device_wall_seconds'] for r in completed if not r['success'])
    previous_note=evidence/'prior_unmetered_attempt.json'
    previous_measured=json.loads(previous_note.read_text())['measured_active_seconds'] if previous_note.exists() else 0.
    elapsed=time.monotonic()-lease_started
    record=dict(arm=arm,step=rung,model=policy.base_sha,final_law=hs,motor_load_seconds=load_seconds,
                exclusive_device_wall_seconds=elapsed+previously_metered+previous_measured,
                final_invocation_seconds=elapsed,prior_failed_invocation_seconds=previously_metered,
                earlier_unmetered_invocation_measured_active_seconds=previous_measured,
                exclusive_time_lower_bound=previous_note.exists(),
                source_registration=digest(source_plan),updates=summaries)
    write(evidence/'verified.json',record);publish(root,arm,rung,hs,digest(evidence/'verified.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['native_return','geometry_return']);p.add_argument('rung',type=int,choices=RUNGS)
    p.add_argument('--port',type=int,default=33220);p.add_argument('--root',type=Path,default=Path('/workspace/libero_backend_v1'))
    run(**vars(p.parse_args()))
