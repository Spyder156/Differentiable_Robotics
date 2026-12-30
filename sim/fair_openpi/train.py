"""Train the pinned upstream pi0.5 action motor and its timing treatments from random weights."""
import hashlib
import json
import os
from pathlib import Path
import time

from flax import serialization
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from bank import Bank,ROOT
from mini import H,MODES,factory

B=8


def loss(model,batch,center,joint):
    observation,target,age,eps,tau=batch
    rgb,q,prev,ids,valid=observation
    pref,mask,h=model.encode(model.spatial(rgb),q,prev,ids,valid)
    n=len(age);r=jnp.arange(n)[:,None];k=jnp.arange(H)
    noise=jnp.concatenate((eps[:,:H],eps[r,age[:,None]+k]),axis=0)
    t=jnp.tile(tau,2)
    x=noise*t[:,None,None]+target*(1-t[:,None,None])
    vel=model.velocity(pref,mask,x,t)
    original=((vel-noise+target)**2).mean()
    if not joint or model.mode=="stock":
        return original,(original,center,jnp.zeros(()))
    # The native flow uses x_t = t*noise + (1-t)*action. At time one its
    # conditional clean forecast from a single Euler step is noise - velocity.
    plan=noise-model.velocity(pref,mask,noise,jnp.ones(2*n))
    p0,p1=jnp.split(plan,2)
    offset=age[:,None]+jnp.arange(4);present=offset<H
    held=p0[r,jnp.minimum(offset,H-1)]
    truth=target[n:,:4,:7]
    def error(candidate):
        v=optax.huber_loss(candidate[...,:7],truth,delta=.4)
        per=v[...,:6].mean(-1)+.35*v[...,6]
        return (per*present).sum(-1)/present.sum(-1)
    e0,e1=error(held),error(p1[:,:4]);adv=jax.lax.stop_gradient(e0-e1)
    if model.mode in ("stock_matched","mixed_fixed"):
        prob=(age>=8).astype(jnp.float32);gate=0.
    else:
        logits=model.score(h[n:],jax.lax.stop_gradient(p0),age)
        target_prob=jax.nn.sigmoid((adv-center[age]).clip(-2,2)/.07)
        prob=jax.nn.sigmoid(logits);gate=optax.sigmoid_binary_cross_entropy(logits,target_prob).mean()
    choose=((1-prob)*e0+prob*e1).mean()
    counts=jnp.bincount(age,length=H)
    average=jnp.zeros(H).at[age].add(adv)/jnp.maximum(counts,1)
    center=jnp.where(counts>0,.98*center+.02*average,center)
    return original+.6*choose+.25*gate,(original,center,choose)


def pack(params):return serialization.to_bytes(params.to_pure_dict())


def unpack(raw,template):
    decoded=serialization.from_bytes(template.to_pure_dict(),raw)
    restored=jax.tree.map(lambda x:x,template)
    restored.replace_by_pure_dict(decoded)
    return restored


def functions(graph,rest,tx):
    def update(params,opt,center,batch,joint):
        def target(p):return loss(nnx.merge(graph,p,rest),batch,center,joint)
        (value,(flow,new_center,choose)),grad=jax.value_and_grad(target,has_aux=True)(params)
        change,opt=tx.update(grad,opt,params)
        return optax.apply_updates(params,change),opt,new_center,jnp.stack((value,flow,choose,optax.global_norm(grad)))
    def infer(params,obs,eps):
        m=nnx.merge(graph,params,rest)
        rgb,q,prev,ids,valid=obs
        pref,mask,h=m.encode(m.spatial(rgb),q,prev,ids,valid)
        return h,m.sample(pref,mask,eps,4)
    def decision(params,h,queues,ages):
        return nnx.merge(graph,params,rest).score(h,queues,ages)
    return jax.jit(update,static_argnums=(4,),donate_argnums=(0,1)),jax.jit(infer),jax.jit(decision)


def calibrate(params,bank,infer,decision,mode):
    chosen={}
    for lo,hi,task,eid in bank.val:
        if hi-lo>H:chosen.setdefault(task,(lo,hi,eid))
    # One rollout-like offline simulation of the hard policy on each source demonstration.
    tables=[];absolute=[];jaw=[]
    for lo,hi,eid in chosen.values():
        idx=np.arange(lo,hi);gen=np.random.default_rng(1080+eid);hs=[];ps=[]
        for j in range(0,len(idx),64):
            ii=idx[j:j+64];padded=np.pad(ii,(0,64-len(ii)),mode="edge")
            obs=bank.observation(padded);eps=gen.standard_normal((64,H,32),dtype=np.float32)
            h,p=jax.device_get(infer(params,obs,eps));hs.append(h[:len(ii)]);ps.append(p[:len(ii)])
        h=np.concatenate(hs);p=np.concatenate(ps);logits=np.full((len(h),H),np.nan,"f")
        sel=np.arange(0,max(0,len(idx)-H),4)
        if len(sel):
            truth=bank.physical(bank.a[idx[sel,None]+np.arange(H)])
            pred=bank.physical(p[sel]);absolute.extend(abs(pred[...,:6]-truth[...,:6]).mean((1,2)).tolist())
            jaw.extend(((pred[...,6]>0)==(truth[...,6]>0)).mean(-1).tolist())
        if mode in ("turn","direct"):
            for age in range(3,H):
                if len(p)<=age:continue
                pos=np.arange(age,len(h))
                for j in range(0,len(pos),64):
                    ii=pos[j:j+64];pad=np.pad(ii,(0,64-len(ii)),mode="edge")
                    score=np.asarray(decision(params,h[pad],p[pad-age],np.full(64,age,dtype=np.int32)))
                    logits[ii,age]=score[:len(ii)]
        tables.append(logits)
    goal=sum((len(t)+7)//8 for t in tables)
    def count(threshold):
        paid=0
        for t in tables:
            last=0;paid+=1
            for i in range(1,len(t)):
                age=i-last
                if age==H or age>=3 and t[i,age]>threshold:last=i;paid+=1
        return paid
    threshold=0.;paid=goal
    if mode in ("direct","turn"):
        vals=np.concatenate([m[np.isfinite(m)] for m in tables])
        levels=np.r_[vals.min()-1,np.quantile(vals,np.linspace(0,1,151)),vals.max()+1]
        threshold=min((abs(count(x)-goal),float(x)) for x in levels)[1];paid=count(threshold)
    return dict(threshold=threshold,calls=paid,fixed8=goal,episodes=len(tables),arm_mae=float(np.mean(absolute)),
                jaw_accuracy=float(np.mean(jaw)),true_action_rows=len(absolute))


def fit(bank,seed,mode,caps,stage_parent=None):
    folder=ROOT/"runs"/f"{mode}_{seed}";folder.mkdir(parents=True,exist_ok=True)
    if all((folder/f"step{k}.json").is_file() for k in caps):return
    model=factory(seed,mode);graph,params,rest=nnx.split(model,nnx.Param,...)
    del model
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(2.e-4,weight_decay=.01))
    counter=sum(v.size for v in jax.tree.leaves(params));initial=hashlib.sha256(pack(params)).hexdigest()
    opt=tx.init(params);center=jnp.zeros(H)
    update,infer,decision=functions(graph,rest,tx)
    gen=np.random.default_rng(8701*seed)
    start=time.monotonic();stats={};signature=bytes(32);first=0
    source_restart=folder/"optimizer.npz"
    restart=folder/"extended_optimizer.npz" if stage_parent else source_restart
    from_disk=restart if restart.exists() else source_restart
    if from_disk.exists():
        with np.load(from_disk) as saved:
            first=int(saved["step"]);prior=folder/f"step{first}.msgpack"
            params=unpack(prior.read_bytes(),params)
            leaves,tree=jax.tree_util.tree_flatten(opt)
            opt=jax.tree_util.tree_unflatten(tree,[jnp.asarray(saved[f"v{i}"]) for i in range(len(leaves))])
            center=jnp.asarray(saved["center"]);gen.bit_generator.state=json.loads(str(saved["rng"]))
            signature=bytes.fromhex(str(saved["draw_sha"]));stats=json.loads(str(saved["stats"]))
    if stage_parent is not None and first<stage_parent:
        parent=json.loads((folder/f"step{stage_parent}.json").read_text())
        raw=(folder/f"step{stage_parent}.msgpack").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==parent["sha256"] and parent["initial_sha"]==initial
        for _ in range(first,stage_parent):
            batch=bank.batch(gen,B)
            signature=hashlib.sha256(signature+batch[1][:,0,:7].tobytes()+batch[-1].tobytes()).digest()
        assert signature.hex()==parent["draw_sha"]
        params=unpack(raw,params);opt=tx.init(params);center=jnp.zeros(H);first=stage_parent
        stats=parent["records"]
        (folder/"extended_parent.json").write_text(json.dumps(dict(steps=first,sha256=parent["sha256"],
            draw_sha=signature.hex(),optimizer="fresh AdamW moments",age_center="zeros"))+"\n")
    for step in range(first+1,max(caps)+1):
        batch=bank.batch(gen,B)
        # This fingerprint tracks actual replay windows and sample noise without hashing images repeatedly.
        signature=hashlib.sha256(signature+batch[1][:,0,:7].tobytes()+batch[-1].tobytes()).digest()
        params,opt,center,values=update(params,opt,center,batch,step>150)
        if step in (1,151) or step%300==0:
            stats[step]=np.asarray(values).tolist()
            if not np.isfinite(stats[step]).all():raise FloatingPointError((mode,seed,step,stats[step]))
            print(mode,seed,step,stats[step],round(time.monotonic()-start,1),flush=True)
        if step not in caps:continue
        record=folder/f"step{step}.json"
        if record.exists():
            old=json.loads(record.read_text())
            assert old["draw_sha"]==signature.hex() and old["initial_sha"]==initial
            continue
        cal=calibrate(params,bank,infer,decision,mode)
        raw=pack(params);path=folder/f"step{step}.msgpack";tmp=path.with_suffix(".part")
        tmp.write_bytes(raw);tmp.replace(path)
        evidence=dict(mode=mode,seed=seed,steps=step,batch=B,initial_sha=initial,draw_sha=signature.hex(),
                      sha256=hashlib.sha256(raw).hexdigest(),parameters=counter,source=cal,records=stats,
                      seconds=time.monotonic()-start)
        if step<9600 or step<max(caps):
            arrays={f"v{i}":np.asarray(x) for i,x in enumerate(jax.tree_util.tree_leaves(opt))}
            with restart.with_suffix(".part").open("wb") as stream:
                np.savez(stream,**arrays,step=step,center=np.asarray(center),rng=json.dumps(gen.bit_generator.state),
                         draw_sha=signature.hex(),stats=json.dumps(stats))
            restart.with_suffix(".part").replace(restart)
        tmp.write_text(json.dumps(evidence,indent=2)+"\n");tmp.replace(record)


def main():
    bank=Bank()
    # Prioritize a mature, matched family across all five treatments before spending on replication.
    for seed in (11,22,33):
        for steps in ((600,2400),(9600,)):
            for mode in MODES:
                fit(bank,seed,mode,steps)
    (ROOT/"fit.complete").touch()


if __name__=="__main__":main()

