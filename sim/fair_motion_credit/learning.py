"""Fit matched native-return clocks without changing the attribution motor."""
import copy
import hashlib
import io
import numpy as np
import torch
from pixel_model import PixelActor, HISTORY

RECIPES=('readout_binary','joint_binary','joint_speed','unified_binary')
SEEDS=(11,22,33)
STEPS=(0,10,30,60,120,240)
PATH_PREFIX=('path.','plan.','direction.')


def tensor_sha(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def paramscope(n):
    if n.startswith(PATH_PREFIX) or n=='offset':return 'clock'
    if n.startswith('camera.'):return 'image'
    if n.startswith('motor.'):return 'motor'
    if n=='queries' or n.startswith('conv_'):return 'unused'
    return 'mixer'


def architecture(base,mode,recipe):
    m=PixelActor(mode).cuda().eval();m.load_state_dict(base)
    active={'clock'}
    if recipe!='readout_binary':active.update(('image','mixer'))
    if recipe=='unified_binary':active.add('motor')
    groups={g:[] for g in active}
    for n,p in m.named_parameters():
        g=paramscope(n);p.requires_grad_(g in active)
        if g in active:groups[g].append(p)
    rates={'clock':4e-4,'image':2.5e-5,'mixer':6e-5,'motor':6e-5}
    return m,torch.optim.AdamW([{'params':groups[k],'lr':rates[k]} for k in sorted(groups)],weight_decay=0)


class Dataset:
    def __init__(self,sens,reward):
        assert np.array_equal(sens['id'],reward['ids'])
        self.x={k:torch.as_tensor(sens[k],device='cuda') for k in ('front','wrist','sensor_q','sensor_prev','language','held','age')}
        self.y=torch.as_tensor(reward['reward'],device='cuda').float()
        self.fit=np.flatnonzero(sens['split']=='fit');self.valid=np.flatnonzero(sens['split']=='validation')
        self.ids=sens['id'];self.scene=sens['scene'];self.task=np.array([v.split('_i')[0] for v in self.scene])
        assert len(self.fit) and len(self.valid) and set(self.scene[self.fit]).isdisjoint(self.scene[self.valid])

    def forward(self,m,ix,donor=None):
        x=self.x;j=ix if donor is None else donor
        h=m.encode(x['front'][j],x['wrist'][j],x['sensor_q'][ix],x['sensor_prev'][ix],x['language'][ix])
        age=x['age'][ix].long().view(-1,1)
        u=m.logit(h,torch.full_like(age,HISTORY-1),age,x['held'][ix]).reshape(-1)
        return u,h[:,-1],m.forecasts(h[:,-1])

    @torch.no_grad()
    def predict(self,m,ix,donors=None):
        acc=[[],[],[]]
        for start in range(0,len(ix),24):
            subset=slice(start,start+24)
            values=self.forward(m,ix[subset],None if donors is None else donors[subset])
            for a,v in zip(acc,values):a.append(v.detach())
        return [torch.cat(a) for a in acc]


def metrics(u,y):
    u=u.detach();y=y.detach();p=u.sigmoid()
    choice=u>0;diff=y[:,0]-y[:,1]
    return dict(rows=len(u),informative=int((diff!=0).sum()),expected=float((y[:,1]+p*diff).mean()),
                now=int(choice.sum()),chosen_total=float(torch.where(choice,y[:,0],y[:,1]).sum()),
                probability_mean=float(p.mean()),score_sd=float(u.std(unbiased=False)))


def rank(h):
    x=h.detach().float();s=torch.linalg.svdvals(x-x.mean(0)).square();p=s/s.sum().clamp_min(1e-10)
    return float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum()))


def kl_exact(u,reference):
    p=u.sigmoid()
    true=(p*(u-reference)+torch.nn.functional.softplus(reference)-torch.nn.functional.softplus(u)).detach()
    return true+(u-u.detach())*(p*(1-p)*(u-reference)).detach()


def grad_diagnostic(m,data,ix,y):
    # Enable the derivative w.r.t. the real normalized RGB that enters the patch convolution.
    rgbs=[]
    def track(module,args):
        x=args[0].detach().requires_grad_(True);rgbs.append(x);return (x,)
    hook=m.camera.patch.register_forward_pre_hook(track)
    try:
        u,_,_=data.forward(m,ix);p=u.sigmoid();diff=y[ix,0]-y[ix,1]
        loss=-(diff*p).mean()
        params=[(n,v) for n,v in m.named_parameters() if v.requires_grad]
        deriv=torch.autograd.grad(loss,[u,*rgbs,*[v for _,v in params]],allow_unused=True)
        analytic=-diff*p*(1-p)/len(ix)
        err=float((deriv[0]-analytic).abs().max().detach())
        assert err<1e-6
        source=deriv[1]
        by={k:0. for k in ('clock','image','mixer','motor')}
        for (n,_),g in zip(params,deriv[1+len(rgbs):]):
            if g is not None:by[paramscope(n)]+=float(g.detach().square().sum())
        image_by_camera=source.reshape(len(ix),HISTORY,2,*source.shape[1:]).detach() if source is not None else None
        return dict(cases=data.ids[ix].tolist(),cost_differences=diff.cpu().tolist(),analytic_max_error=err,
                    param_l2={k:float(np.sqrt(v)) for k,v in by.items()},
                    normalized_image_gradient_l2=None if image_by_camera is None else [float(image_by_camera[:,:,c].norm()) for c in (0,1)])
    finally:hook.remove()


@torch.inference_mode()
def source_display_projection(m,data):
    surfaces=[]
    def save(module,args,res):
        surfaces.append((args[0][...,:res.shape[-1]]+res).detach().float().reshape(-1,res.shape[-1]).cpu())
    listener=m.path.register_forward_hook(save)
    try:data.predict(m,data.fit)
    finally:listener.remove()
    values=torch.cat(surfaces);mean=values.mean(0);_,scale,v=torch.linalg.svd(values-mean,full_matrices=False)
    return dict(mean=mean.tolist(),basis=v[:3].tolist(),source_states=len(values),
                fractions=(scale[:3].square()/scale.square().sum().clamp_min(1e-12)).tolist())

def train(base,data,mode,recipe,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    m,opt=architecture(base,mode,recipe)
    fit,valid=data.fit,data.valid
    y=data.y[:,2:] if recipe=='joint_speed' else data.y[:,:2]
    with torch.no_grad():m.offset.sub_(data.predict(m,fit)[0].median())
    ref=copy.deepcopy(m).eval().requires_grad_(False)
    nonzero=fit[(y[fit,0]!=y[fit,1]).cpu().numpy()]
    ix=np.asarray(list(nonzero[:12])+list(np.setdiff1d(fit,nonzero)[:max(1,12-min(12,len(nonzero)))]),dtype=int)
    first=grad_diagnostic(m,data,ix,y)
    selected=None;schedule=hashlib.sha256();checks=[];best=(-1.,-1)
    for step in range(241):
        if step in STEPS:
            a,_,_=data.predict(m,fit);b,_,_=data.predict(m,valid)
            af=metrics(a,y[fit]);bv=metrics(b,y[valid]);key=(bv['expected'],-step)
            checks.append(dict(step=step,fit=af,validation=bv))
            if key>best:
                best=key;selected={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if step==240:break
        ids=rng.choice(fit,size=24,replace=True);schedule.update(ids.astype('<i8').tobytes())
        u,_,forecast=data.forward(m,ids)
        with torch.no_grad():initial,_,teacher=data.forward(ref,ids)
        delta=y[ids,0]-y[ids,1]
        loss=-(delta*u.sigmoid()).mean()+.04*kl_exact(u,initial).mean()
        if recipe=='unified_binary':loss=loss+.5*torch.nn.functional.mse_loss(forecast,teacher)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in m.parameters() if p.requires_grad),2.)
        opt.step()
    last={k:v.detach().cpu().clone()for k,v in m.state_dict().items()}
    m.load_state_dict(selected)
    all_ids=np.r_[fit,valid]
    new,h_new,a_new=data.predict(m,all_ids);initial,h_ref,a_ref=data.predict(ref,all_ids)
    donor=[];anchors=[]
    for i in fit:
        pool=fit[(data.task[fit]==data.task[i])&(data.scene[fit]!=data.scene[i])]
        if len(pool):
            j=int.from_bytes(hashlib.sha256(data.ids[i].encode()).digest()[:4],'big')%len(pool)
            anchors.append(i);donor.append(pool[j])
    if anchors:
        v0=data.predict(m,np.asarray(anchors))[0];v1=data.predict(m,np.asarray(anchors),np.asarray(donor))[0]
        swap=dict(rows=len(anchors),mean_abs_score_change=float((v0-v1).abs().mean()),zero_threshold_flips=int(((v0>0)!=(v1>0)).sum()))
    else:swap=None
    before_motor=tensor_sha({k:v for k,v in base.items() if k.startswith('motor.')})
    after_motor=tensor_sha({k:v for k,v in selected.items() if k.startswith('motor.')})
    if recipe!='unified_binary':assert before_motor==after_motor
    if not len(nonzero):assert -best[1]==0,'Absent a native outcome gradient, selection should retain initialization'
    meta=dict(mode=mode,recipe=recipe,seed=seed,selected=-best[1],source_fit=len(fit),source_validation=len(valid),
              fit_nonconstant=len(nonzero),stream=schedule.hexdigest(),steps=checks,gradient=first,training_return='speed' if recipe=='joint_speed' else 'binary',
              trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),rank_initial=rank(h_ref),rank_selected=rank(h_new),
              score_mean_abs_change=float((new-initial).abs().mean()),changed_choices=int(((new>0)!=(initial>0)).sum()),
              normalized_forecast_drift=float((a_new-a_ref).abs().mean()),fit_camera_donor=swap,
              action_head_unchanged=before_motor==after_motor,common_motor_at_deployment=recipe!='unified_binary',
              observer_camera_before=tensor_sha({k:v for k,v in base.items() if k.startswith('camera.')}),
              observer_camera_after=tensor_sha({k:v for k,v in selected.items() if k.startswith('camera.')}))
    meta['display_source_pca']=source_display_projection(m,data)
    return m,last,meta
