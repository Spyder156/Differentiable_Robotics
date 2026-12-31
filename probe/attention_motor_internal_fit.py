"""Matched velocity-target training and unseen-instruction evaluation on pinned public LIBERO."""
import hashlib,json,time
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from attention_motor_internal import ROOT,H,ARMS,initialize,load_parent,contexts,sample,velocity
from attention_motor_internal_bank import Source


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def run(bank,seed,arm,held=False):
    graph,theta,rest,parent=load_parent(seed);bank.images(graph,theta,rest,seed)
    folder=ROOT/'fits';folder.mkdir(exist_ok=True);path=folder/f'{arm}_{seed}.npz'
    depth=2 if arm=='two' else 1
    if path.with_suffix('.json').exists() and not held:return
    @jax.jit
    def predict(base_params,w,obs,noise):
        base=nnx.merge(graph,base_params,rest);cells,q,prev,ids,mask=obs
        pref,valid,mem=contexts(base,w,cells.astype(jnp.float32),q,prev,ids,mask,arm)
        ours=sample(base,w,pref,valid,mem,noise,depth)
        return ours,base.sample(pref,valid,noise,4)
    tx=optax.chain(optax.clip_by_global_norm(1),optax.adamw(1e-4,weight_decay=.01))
    def obj(w,base_params,obs,y,n,t):
        base=nnx.merge(graph,base_params,rest);cells,q,prev,ids,mask=obs
        pref,valid,mem=contexts(base,w,cells.astype(jnp.float32),q,prev,ids,mask,arm)
        tau=t[:,None,None];x=tau*n+(1-tau)*y
        pred=velocity(base,w,pref,valid,mem,x,t,depth)
        loss=jnp.square(pred-(n-y)).mean()
        return loss
    @jax.jit
    def update(base,w,opt,obs,y,n,t):
        loss,g=jax.value_and_grad(obj)(w,base,obs,y,n,t)
        dx,opt=tx.update(g,opt,w)
        norms=jnp.stack([jnp.linalg.norm(g[k]) for k in ('write','readout','q','state')])
        return optax.apply_updates(w,dx),opt,jnp.r_[loss,norms]
    def score(w,split):
        index=bank.sets[split];gen=np.random.default_rng(19304)
        selected=np.concatenate([gen.choice(index[bank.task[index]==task],24,replace=False) for task in np.unique(bank.task[index])])
        groups={};worst=0.
        for pos in range(0,len(selected),8):
            ix=selected[pos:pos+8];obs,target=bank.get(ix);rng=np.random.default_rng(1293+pos)
            a,p=map(np.asarray,predict(theta,w,obs,rng.standard_normal(target.shape,dtype='f')))
            worst=max(worst,float(abs(a-p).max()))
            for i,task in enumerate(bank.task[ix]):
                g=groups.setdefault(int(task),[])
                ap,pp,tr=map(bank.physical,(a[i],p[i],target[i]))
                g.append([float(abs(v[:,:6]-tr[:,:6]).mean()) for v in (ap,pp)]+[float((v[:,6]!=tr[:,6]).mean()) for v in (ap,pp)])
        return dict(by_task={k:np.mean(v,0).tolist() for k,v in groups.items()},windows=len(selected),stock_plan_maxdiff=worst,
                    measures=['adapted_arm_mae','parent_arm_mae','adapted_jaw_error','parent_jaw_error'])
    w=initialize(seed)
    if held:
        with np.load(path) as z:w={k:jnp.array(z[k]) for k in z.files}
        write(folder/f'{arm}_{seed}_held.json',score(w,'held'));return
    opt=tx.init(w);rng=np.random.default_rng(4783+seed);draw=hashlib.sha256();start=time.monotonic()
    zero=score(w,'validation');assert zero['stock_plan_maxdiff']<1e-5,zero
    vals={'0':zero};trace=[]
    for step in range(1,2401):
        ix=rng.choice(bank.sets['train'],8);obs,y=bank.get(ix)
        eps=rng.standard_normal(y.shape,dtype='f');t=(rng.beta(1.5,1,len(ix))*.999+.001).astype('f')
        for v in (ix,eps,t):draw.update(v.tobytes())
        w,opt,v=update(theta,w,opt,obs,y,eps,t)
        if step in (1,2,600,1200,1800,2400):
            row=np.asarray(v).tolist();assert np.isfinite(row).all()
            trace.append(dict(step=step,loss=row[0],gradient=dict(zip(('suffix_write','velocity_readout','query','spatial_state'),row[1:]))))
            print(arm,seed,step,row,flush=True)
        if step in (600,2400):vals[step]=score(w,'validation')
    with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**jax.device_get(w))
    path.with_suffix('.tmp').replace(path)
    write(path.with_suffix('.json'),dict(arm=arm,seed=seed,parent=parent,sha256=sha(path),steps=2400,draw=draw.hexdigest(),seconds=time.monotonic()-start,source_validation=vals,trace=trace,trainable_parameters=sum(v.size for v in w.values()),normalization_sha=sha(ROOT/'normalization.json')))
    print('saved',path,flush=True)


def main():
    bank=Source();out=ROOT/'fits';out.mkdir(exist_ok=True)
    write(out/'source.json',dict(roster=sha(ROOT/'roster.json'),protocol=sha(ROOT/'protocol.json'),eligible={k:len(v) for k,v in bank.sets.items()},episodes={k:len([r for r in bank.rows if r['split']==k]) for k in bank.sets}))
    for seed in (11,22,33):
        for arm in ARMS:run(bank,seed,arm)
    lock={p.name:sha(p) for p in sorted(out.glob('*.npz'))}
    assert len(lock)==9
    write(out/'weights_lock.json',lock)
    for seed in (11,22,33):
        for arm in ARMS:
            if not (out/f'{arm}_{seed}_held.json').exists():run(bank,seed,arm,True)
    (out/'complete').touch()

if __name__=='__main__':main()
