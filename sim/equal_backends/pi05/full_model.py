"""Full, randomly initialized released LIBERO architecture and causal prefix extension."""
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import model as api, pi0, pi0_config

H=10
D=2048
T=3
MODES=('stock','fixed','turn','direct')


def unit(x):
    return x/jnp.sqrt(jnp.maximum(jnp.square(x).sum(-1,keepdims=True),1.e-10))


def signed_signal(path):
    a,b=path[:,1]-path[:,0],path[:,2]-path[:,1]
    adequate=(jnp.square(a).sum(-1)>1.e-10)&(jnp.square(b).sum(-1)>1.e-10)
    return jnp.where(adequate[:,None],unit(b)-unit(a),0)


def make(seed,mode):
    if mode not in MODES:
        raise ValueError(mode)
    cfg=pi0_config.Pi0Config(pi05=True,action_horizon=H,discrete_state_input=False)
    # Pi0Config.create constructs all SigLIP, Gemma, action-expert and embedding weights
    # from this RNG. No training-config loader, external parameter tree or LoRA is used.
    trunk=cfg.create(jax.random.PRNGKey(seed))
    return Full(trunk,mode,nnx.Rngs(jax.random.PRNGKey(seed+1009)))


class Full(nnx.Module):
    def __init__(self,trunk,mode,rngs):
        self.trunk=trunk
        self.mode=mode
        if mode=='stock':return
        self.patch=nnx.Linear(8*8*3,128,rngs=rngs)
        self.position=nnx.Param(.02*jax.random.normal(rngs.params(),(2,49,128)))
        self.read=nnx.Linear(D+8,256,rngs=rngs)
        self.integrate=nnx.Linear(D+256+8,D,rngs=rngs)
        self.qkv=nnx.Linear(D,3*D,rngs=rngs)
        self.write=nnx.Linear(D,D,rngs=rngs)
        self.norm=nnx.LayerNorm(D,rngs=rngs)
        self.queue=nnx.Linear(10*8+1,D,rngs=rngs)
        self.path=nnx.Linear(D,D,rngs=rngs)
        self.orientation=nnx.Linear(D,D,rngs=rngs)
        self.offset=nnx.Param(jnp.zeros(()))

    def history(self,tiny,robots,ids,mask):
        # B × 3 actually observed timestamps, each with exterior and wrist images.
        b,t=tiny.shape[:2]
        parts=tiny.reshape(b,t,2,7,8,7,8,3).transpose(0,1,2,3,5,4,6,7).reshape(b,t,2,49,192)
        patches=self.patch(parts.astype(jnp.float32)/127.5-1)+self.position.value
        words=self.trunk.PaliGemma.llm(ids,method='embed').astype(jnp.float32)
        goal=(words*mask[...,None]).sum(1)/jnp.maximum(mask.sum(1,keepdims=True),1)
        goal=jnp.broadcast_to(goal[:,None],(b,t,D))
        query=self.read(jnp.concatenate([goal,robots],-1)).reshape(b,t,2,1,128)
        prob=jax.nn.softmax((patches*query).sum(-1)/(128**.5),axis=-1)
        spatial=(prob[...,None]*patches).sum(-2).reshape(b,t,256)
        states=self.integrate(jnp.concatenate([spatial,robots,goal],-1))
        q,k,v=jnp.split(self.qkv(self.norm(states)),3,axis=-1)
        logits=jnp.einsum('btd,bsd->bts',q,k)/(D**.5)
        weights=jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((t,t),bool)),logits,-1.e9),axis=-1)
        return self.norm(states+self.write(weights@v))

    def opening(self,h,queue,age):
        elapsed=jnp.maximum(age[:,None]+jnp.array([-4,-2,0])[None,:],0)
        valid=jnp.arange(H)[None,None,:]>=elapsed[...,None]
        ordered=jnp.concatenate([jnp.where(valid[...,None],queue[:,None,:,:7],0),valid[...,None]],-1)
        plan=self.queue(jnp.concatenate([ordered.reshape(len(h),T,H*8),elapsed[...,None]/H],-1))
        path=h+self.path(jax.nn.silu(plan+h))
        orient=unit(self.orientation(plan[:,-1]+h[:,1]))
        signal=signed_signal(path) if self.mode=='turn' else unit(path[:,-1])
        return jnp.sqrt(D)*(orient*signal).sum(-1)+self.offset.value



class PrefixView:
    """Proxy through the upstream flow loss and Euler sampler with one extra prefix token."""
    def __init__(self,trunk,context):
        self.trunk=trunk;self.context=context
        self.action_horizon=trunk.action_horizon;self.action_dim=trunk.action_dim
        self.PaliGemma=trunk.PaliGemma
        self.embed_suffix=trunk.embed_suffix;self.action_out_proj=trunk.action_out_proj

    def embed_prefix(self,obs):
        x,m,a=self.trunk.embed_prefix(obs)
        if self.context is None:return x,m,a
        return (jnp.concatenate([x,self.context[:,None].astype(x.dtype)],1),
                jnp.concatenate([m,jnp.ones((len(m),1),bool)],1),jnp.concatenate([a,jnp.zeros(1,bool)]))


def observation(batch):
    rgb,jaw,ids,mask=batch['rgb'],batch['robot'][:,-1,:8],batch['ids'],batch['mask']
    b=len(rgb)
    images={'base_0_rgb':rgb[:,0],'left_wrist_0_rgb':rgb[:,1],'right_wrist_0_rgb':jnp.zeros_like(rgb[:,0])}
    return api.Observation.from_dict(dict(image=images,image_mask={k:jnp.full((b,),k!='right_wrist_0_rgb') for k in images},
        state=jnp.pad(jaw,((0,0),(0,24))),tokenized_prompt=ids,tokenized_prompt_mask=mask))


def context(m,b):
    return None if m.mode=='stock' else m.history(b['tiny'],b['robot'],b['ids'],b['mask'])


def view(m,z):
    return PrefixView(m.trunk,None if z is None else z[:,-1])


def one_euler(v,obs,eps):
    # Exactly one standard sampler Euler step from independent pure noise.
    obs=api.preprocess_observation(None,obs,train=False)
    pref,mask,ar=v.embed_prefix(obs)
    suffix,sm,sa,cond=v.embed_suffix(obs,eps,jnp.ones((len(eps),),jnp.float32))
    present=jnp.concatenate((mask,sm),1); flags=jnp.concatenate((ar,sa))
    (_,y),_=v.PaliGemma.llm([pref,suffix],mask=pi0.make_attn_mask(present,flags),
            positions=jnp.cumsum(present,axis=1)-1,adarms_cond=[None,cond])
    return eps-v.action_out_proj(y[:,-H:])


def objective(m,b,rng,auxiliary,train=True):
    obs=observation(b);targets=b['a'];z=context(m,b);v=view(m,z)
    # The stock arm calls the original implementation with the original class.
    flow=(m.trunk.compute_loss(rng,obs,targets,train=train) if m.mode=='stock'
          else pi0.Pi0.compute_loss(v,rng,obs,targets,train=train)).mean()
    zeros=jnp.zeros(3)
    if m.mode=='stock' or not auxiliary:return flow,jnp.r_[flow,zeros]
    n=len(targets)//2;age=b['age']
    eps=jax.random.normal(jax.random.fold_in(rng,51),(n,H,32))
    estimate=one_euler(v,obs,jnp.concatenate([eps,eps]))
    old,new=jnp.split(estimate,2);i=jnp.arange(n)[:,None]
    pos=age[:,None]+jnp.arange(4);valid=pos<H
    def cost(p):
        err=jnp.abs(p[...,:7]-targets[n:,:4,:7]);smooth=jnp.where(err<1,.5*err**2,err-.5)
        return (smooth.mean(-1)*valid).sum(-1)/jnp.maximum(valid.sum(-1),1)
    carry,refresh=cost(old[i,jnp.minimum(pos,H-1)]),cost(new[:,:4])
    if m.mode=='fixed':
        prob=(age>=5).astype(jnp.float32);gateloss=jnp.float32(0)
    else:
        logit=m.opening(z[n:],jax.lax.stop_gradient(old),age);prob=jax.nn.sigmoid(logit)
        goal=jax.lax.stop_gradient(jax.nn.sigmoid((carry-refresh)/.15))
        gateloss=(jax.nn.softplus(logit)-goal*logit).mean()
    ordered=((1-prob)*carry+prob*refresh).mean()
    return flow+.5*ordered+.15*gateloss,jnp.stack([flow,ordered,gateloss,prob.mean()])
