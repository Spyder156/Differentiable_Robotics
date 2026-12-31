"""Match sample, noise and update count across the three continued fixed-cadence policies."""
import hashlib, json, os, time
from pathlib import Path
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from bank import Bank
from measured_feedback import increment,normalize
from mini import H
from train import unpack,pack
from residual import Residual

OUT=Path('/workspace/care_motor')
ARMS=('stock','residual','sensory')
def save(path,data):
    part=path.with_suffix('.part');part.write_bytes(data);part.replace(path)
def record(path,obj):save(path,(json.dumps(obj,indent=2)+'\n').encode())
def raw_motion(bank):
    lo,span=map(np.array,bank.norm['q'])
    # Use the original pre-normalization physical state, including proper orientation increments.
    from bank import ROOT
    raw=np.empty_like(bank.prev)
    for start,end,_,eid,_,_ in bank.roster:
        with np.load(ROOT/'data'/f'ep{eid}.npz') as f:q=f['q']
        raw[start]=0;raw[start+1:end]=increment(q[1:],q[:-1])
    lo,hi=np.quantile(raw[bank.splits['train']],[.01,.99],axis=0).astype('f')
    norm=[lo.tolist(),np.maximum(hi-lo,1e-5).tolist()];record(OUT/'delta.json',norm)
    bank.prev=normalize(raw,norm)
def init(seed,arm, model_type=Residual):
    m=model_type(seed,arm)
    g,theta,rest=nnx.split(m.base,nnx.Param,...)
    parent=OUT/'parents'/f'stock_{seed}'/'step38400.msgpack'
    raw=parent.read_bytes(); sha=hashlib.sha256(raw).hexdigest()
    assert sha==json.loads(parent.with_suffix('.json').read_text())['sha256']
    m.base=nnx.merge(g,unpack(raw,theta),rest)
    return m,sha
def source_bank(bank,seed, basis=None):
    """Cache only frozen-parent plans/targets on genuine fixed8 grid points."""
    m,_=init(seed,'stock'); g,p,r=nnx.split(m.base,nnx.Param,...)
    @jax.jit
    def infer(p,inputs,target_rgb,noise):
        b=nnx.merge(g,p,r);rgb,q,d,ids,mask=inputs
        spatial=b.spatial(rgb[:,-1:]);pref,valid,_=b.encode(spatial,q[:,-1:],d[:,-1:],ids[:,-1:],mask[:,-1:])
        plan=b.sample(pref,valid,noise,4)
        future=b.spatial(target_rgb); dis=future.astype(jnp.float32)-spatial[:,0].astype(jnp.float32)
        # Unnormalized patch displacement in the frozen teacher's 64-D space.
        if basis is None:
            change=jnp.sqrt(jnp.mean(dis**2,axis=-1)+1e-8).reshape(len(q),32)
        else:
            change=(dis @ basis).reshape(len(q),-1)
        return plan,change
    idx=np.concatenate([np.arange(lo,hi-H+1,8) for lo,hi,*_ in bank.roster])
    source=np.isin(idx,bank.splits['train']);gen=np.random.default_rng(seed+107)
    plans=[];targets=[];n=32
    for k in range(0,len(idx),n):
        select=idx[k:k+n];ii=np.pad(select,(0,n-len(select)),mode='edge')
        a,b=infer(p,bank.observation(ii),bank.rgb[ii+4],gen.standard_normal((n,H,32),dtype='f'))
        plans.append(np.asarray(a)[:len(select)]);targets.append(np.asarray(b)[:len(select)])
    ps=np.concatenate(plans); sensor=np.c_[np.concatenate(targets),bank.q[idx+4]-bank.q[idx]]
    mu=sensor[source].mean(0);scale=sensor[source].std(0).clip(.01,None);sensor=((sensor-mu)/scale).clip(-6,6)
    held=np.roll(ps,1,axis=0);ages=(idx>bank.floor[idx]).astype('i')*8;held[ages==0]=0
    return idx,source,held,ages,sensor
def train_one(bank,cached,seed,arm, destination=OUT, model_type=Residual):
    idx,src,held,age,sensor=cached
    dest=destination/'runs'/f'{arm}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'step4800.json').exists():return
    m,sha=init(seed,arm,model_type); graph,p,rest=nnx.split(m,nnx.Param,...)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-4,weight_decay=.01)); opt=tx.init(p)
    def objective(p,obs,old,cursor,a,noise,t,ref):
        m=nnx.merge(graph,p,rest);rgb,q,d,ids,mask=obs
        pref,valid,state=m.encode(m.base.spatial(rgb),q,d,ids,mask,old,cursor)
        x=noise*t[:,None,None]+a*(1-t[:,None,None])
        vel=m.base.velocity(pref,valid,x,t)
        flow=((vel-noise+a)**2).mean()
        # Pure-noise action forecast: current/future expert action is unavailable here.
        if arm=='sensory':
            clean=noise-m.base.velocity(pref,valid,noise,jnp.ones(len(a)))
            err=optax.huber_loss(m.forecast(state,clean),ref).mean()
        else:err=jnp.array(0.)
        return flow+.05*err,(flow,err)
    @jax.jit
    def update(p,opt,*inputs):
        (loss,sub),grad=jax.value_and_grad(objective,has_aux=True)(p,*inputs)
        upd,opt=tx.update(grad,opt,p)
        return optax.apply_updates(p,upd),opt,jnp.array([loss,*sub,optax.global_norm(grad.write)])
    @jax.jit
    def sample(p,obs,old,cursor,noise):
        m=nnx.merge(graph,p,rest);rgb,q,d,ids,valid=obs; cells=m.base.spatial(rgb)
        pref,mask,_=m.encode(cells,q,d,ids,valid,old,cursor)
        orig,origmask,_=m.base.encode(cells,q,d,ids,valid)
        return m.base.sample(pref,mask,noise,4),m.base.sample(orig,origmask,noise,4)
    gen=np.random.default_rng(37119+seed); trace=[];draw=hashlib.sha256();start=time.monotonic()
    vs=np.random.default_rng(4314).choice(np.flatnonzero(~src),512,replace=False)
    def evaluate(step):
        result=[];maxdelta=0.
        for off in range(0,len(vs),16):
            jj=vs[off:off+16]; ii=idx[jj]
            eps=np.random.default_rng(239+off).standard_normal((len(ii),H,32),dtype='f')
            pred,base=map(np.asarray,sample(p,bank.observation(ii),held[jj],age[jj],eps))
            truth=bank.physical(bank.a[ii[:,None]+np.arange(H)])
            result.append((bank.physical(pred)-truth).reshape(-1,7))
            maxdelta=max(maxdelta,float(abs(pred-base).max()))
        err=np.concatenate(result);return dict(arm_mae=float(abs(err[:,:6]).mean()),jaw_accuracy=float((err[:,6]==0).mean()),native_rows=len(err),stock_delta=maxdelta)
    parity=evaluate(0);assert parity['stock_delta']==0,parity
    record(dest/'parity.json',parity)
    for step in range(1,4801):
        jj=gen.choice(np.flatnonzero(src),8); ii=idx[jj]
        a=np.zeros((8,H,32),'f');a[:,:,:7]=bank.a[ii[:,None]+np.arange(H)]
        eps=gen.standard_normal(a.shape,dtype='f');t=(gen.beta(1.5,1,8)*.999+.001).astype('f')
        draw.update(ii.tobytes());draw.update(eps.tobytes())
        p,opt,s=update(p,opt,bank.observation(ii),held[jj],age[jj],a,eps,t,sensor[jj])
        if step==1 or step%600==0:
            v=np.asarray(s).tolist(); assert np.isfinite(v).all();trace.append([step,*v]);print(seed,arm,trace[-1],flush=True)
        if step in (1200,4800):
            cal=evaluate(step);raw=pack(p);save(dest/f'step{step}.msgpack',raw)
            record(dest/f'step{step}.json',dict(parent=sha,sha256=hashlib.sha256(raw).hexdigest(),source=cal,draw=draw.hexdigest(),seed=seed,arm=arm,step=step,trace=trace,seconds=time.monotonic()-start))
def main():
    bank=Bank();raw_motion(bank)
    for seed in (11,22,33):
        if all((OUT/'runs'/f'{arm}_{seed}'/'step4800.json').exists() for arm in ARMS):continue
        c=source_bank(bank,seed)
        for arm in ARMS:train_one(bank,c,seed,arm)
    (OUT/'fit.complete').touch()
if __name__=='__main__':main()
