"""Independent, prospectively registered terminal credit into a full-width causal attention layer."""
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from benchmark_runtime import NativePolicy
from enroll import enroll
from eligibility import resolve
from paired_env import start
from pilot_data import digest,write
import return_law as law
from source_fit import LR,load_state,snapshot_state,when_collected,update


def extend(head):
    keys=jax.random.split(jax.random.PRNGKey(11249),3)
    weights={f'attention_{letter}':jax.random.normal(k,(law.WIDTH,law.WIDTH),dtype=jnp.float32)/jnp.sqrt(law.WIDTH)
             for letter,k in zip('qkv',keys)}
    weights['attention_out']=jnp.zeros((law.WIDTH,law.WIDTH),'f')
    return {**head,**weights}


@jax.jit
def attention_map(p,h):
    parent={key:v for key,v in p.items() if not key.startswith('attention_')}
    z=law.unit(law.mix(parent,h))*jnp.sqrt(law.WIDTH)
    q=z@p['attention_q'];k=z@p['attention_k'];logits=q@jnp.swapaxes(k,-1,-2)/jnp.sqrt(law.WIDTH)
    return jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((3,3),bool)),logits,-1.e30),axis=-1)


def run(root,port,check_capacity=False):
    assert (root/'native/paired_reset.ready').exists()
    if check_capacity:
        deadline=json.loads((root/'code/billing_clock.json').read_text())['deadline_epoch']
        prior_cost=json.loads((root/'return_evidence/geometry_return/step002048/verified.json').read_text())['exclusive_device_wall_seconds']
        projected=prior_cost*1.35+180
        available=deadline-time.time()-45*60
        write(root/'return_evidence/attention_capacity.json',dict(measured_previous_source_seconds=prior_cost,
            projected_seconds=projected,remaining_before_drain_seconds=available,admitted=projected<=available))
        if projected>available:return
    lease_start=time.monotonic()
    base=root/'outputs/turn/step002048'; prior=root/'outputs/geometry_return/step000512'
    ref=root/'outputs/geometry_return/step002048';out=root/'outputs/geometry_attention/step002048'
    if (out/'receipt.json').exists():return
    confirmed=json.loads((root/'confirmation/registration.json').read_text())
    assert confirmed['layouts']==[25,49] and confirmed['held_starts']==80
    warm=law.load(prior/'law.npz');past=json.loads((prior/'receipt.json').read_text());matched=json.loads((ref/'receipt.json').read_text())
    assert past['law_sha256']==law.digest(warm) and matched['base_receipt_sha256']==digest(base/'receipt.json')
    head=extend(warm);opt=optax.adam(LR)
    old,_=load_state(prior/'return_optimizer.npz',opt.init(warm));blank,empty=opt.init(head)
    state=(blank._replace(count=old.count,mu={**blank.mu,**old.mu},nu={**blank.nu,**old.nu}),empty)
    policy=NativePolicy.from_motor(root,'geometry_attention',base,head)
    dest=root/'return_evidence/geometry_attention/step002048';dest.mkdir(parents=True,exist_ok=True)
    groups=enroll(root/'registry')['2048'];history=[];env=start(port)
    try:
        env.fresh_reset('spatial',0,21)
        for i,enrolled in enumerate(groups):
            rows,mask_sha=resolve(root,2048,i,enrolled)
            f=dest/f'batch{i}';f.mkdir(exist_ok=True);report=f/'update.json';version=law.digest(policy.head)
            if report.exists():
                stat=json.loads(report.read_text());assert stat['before']==version
                policy.head=law.load(f/'after.npz');assert law.digest(policy.head)==stat['after']
                state=load_state(f/'optimizer.npz',state);history.append(stat);continue
            t=time.monotonic()
            for row in rows:when_collected(env,policy,row,f,version)
            seconds=time.monotonic()-t;t=time.monotonic()
            before=policy.head;after,state,stats=update(policy,opt,state,rows,f)
            kl=[];delta=[];primary_first=[]
            for row in rows:
                with np.load(f/(row['id']+'.npz')) as d:
                    # First, middle and last actual launch per enrolled source trajectory.
                    seq=d['history'];idx=np.unique(np.array([0,len(seq)//2,len(seq)-1]));z=seq[idx]
                    a=np.asarray(attention_map(before,z));b=np.asarray(attention_map(after,z))
                    delta.append(float(np.mean(np.abs(a-b))));kl.append(float(np.mean(np.sum(a*np.log((a+1.e-20)/(b+1.e-20)),axis=-1))))
                if i==0:
                    reference_group=root/'return_evidence/geometry_return/step002048/batch0'
                    with np.load(reference_group/(row['id']+'.summary.npz')) as x,np.load(f/(row['id']+'.summary.npz')) as y:
                        primary_first.append(dict(id=row['id'],same_actions=bool(np.array_equal(x['a'],y['a'])),same_cuts=bool(np.array_equal(x['open'],y['open']))))
            stats.update(registered_denominator=20,common_mask_sha256=mask_sha,batch_loss=sum(stats['whole_episode_losses'])/20,source_collection_wall_seconds=seconds,update_wall_seconds=time.monotonic()-t,
                         actual_source_attention_mean_absolute_change=float(np.mean(delta)),actual_source_attention_KL=float(np.mean(kl)),
                         initial_identity_reference=primary_first,optimizer='Adam',learning_rate=LR)
            policy.head=after;law.save(f/'after.npz',after);snapshot_state(f/'optimizer.npz',state);write(report,stats);history.append(stats)
    finally:env.close()
    out.mkdir(parents=True,exist_ok=True);law_sha=law.save(out/'law.npz',policy.head)
    snapshot_state(out/'return_optimizer.npz',state)
    elapsed=time.monotonic()-lease_start
    write(dest/'verified.json',dict(arm='geometry_attention',step=2048,model=policy.base_sha,
         reference=matched['law_sha256'],warm_prior=past['law_sha256'],final_law=law_sha,updates=history,
         source_registration=digest(root/'return_evidence/source_plan.json'),exclusive_device_wall_seconds=elapsed))
    total_return=past['measured_return_device_lease_seconds']+elapsed
    supervised=matched['measured_supervised_device_lease_seconds']
    receipt=dict(matched)
    receipt.update(arm='geometry_attention',law_sha256=law_sha,law_file_sha256=digest(out/'law.npz'),
         measured_return_device_lease_seconds=total_return,training_device_hours=(supervised+total_return)/3600,
         source_return_receipt_sha256=digest(dest/'verified.json'),protocol=digest(root/'code/bench/attention_protocol.json'),
         registration=digest(root/'confirmation/registration.json'),added_return_attention_parameters=4*law.WIDTH**2,
         shared_warm_law_sha256=past['law_sha256'],actual_supervised_updates=2048)
    write(out/'receipt.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/workspace/libero_backend_v1'));p.add_argument('--port',type=int,default=33220)
    p.add_argument('--check-capacity',action='store_true')
    run(**vars(p.parse_args()))
