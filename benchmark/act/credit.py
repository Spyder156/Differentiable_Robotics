"""Each physically issued ACT chunk owns its draw and the survival law to renewal/censoring."""
import math,time
import numpy as np,torch
from torch.nn import functional as F
from model import feasible
from replay_clock import verify_choices
def apply(m,trajectories,optimizer,normalizer_episodes=None):
    from physical import th,logz
    started=time.monotonic();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
    optimizer.zero_grad(set_to_none=True)
    summary=[];objective=0.
    for x in trajectories:
        body=th(np.asarray(x['body'],'f'));t=torch.arange(len(body),device='cuda')
        if 'prefix_body' in x:
            prefix=th(np.asarray(x['prefix_body'],'f'));body=torch.cat((prefix,body));t=t+len(prefix)
        win=body[(t[:,None]+torch.arange(-4,1,device='cuda')).clamp_min(0)]
        la=th(np.asarray(x['launch'])).long()
        ptr=m.states(win,route=True) if m.geometric else None
        mean=m.mean(win[la],ptr[la] if m.geometric else None)
        z=th(np.asarray(x['z'],'f')).detach();latent=logz(z,mean)
        old=th(np.asarray(x['zlp'],'f'))
        delta=float((latent-old).detach().abs().max());assert delta<.025,('latent replay',delta)
        duration=torch.zeros_like(latent);err=0.;precision_checks=[]
        opt=np.flatnonzero(x['optional'])
        if m.geometric and len(opt):
            age=th(np.asarray(x['age'])[opt]).float();left=th(np.asarray(x['left'])[opt]).float()
            prior=[];horizon=x.get('wide_horizon',0)
            if horizon:from model import episode_feasible
            for i in opt:
                a,b=(episode_feasible(horizon,int(i),int(x['age'][i]),int(x['left'][i])) if horizon else feasible(i%60,x['age'][i],x['left'][i]));prior.append(math.log(a/b))
            if horizon:age=age*.2;left=left*(6/(horizon//10))
            due=th(np.asarray(x['due'],'f')[opt]);logits=m.clock(ptr[opt],due,age,left)+th(np.array(prior,'f'))
            decisions=th(np.array(x['renew'],bool)[opt]);clp=F.logsigmoid(torch.where(decisions,logits,-logits))
            clp,err,precision_checks=verify_choices(m,trajectories,x,opt,age,left,prior,decisions,due,clp,th(np.array(x['clp'],'f')[opt]))
            owner=th(np.asarray(x['owner'])[opt]).long();assert int(owner.min())>=0
            duration=duration.index_add(0,owner,clp)
        coeff=1 if x['success'] else -1
        # The fixed factor 32 is shared across all arms; no realized time/length/plan count normalizer.
        loss=-coeff*(latent+duration).sum()/(32*(normalizer_episodes or len(trajectories)));loss.backward();objective+=float(loss.detach())
        summary.append(dict(id=x['case']['id'],coefficient=coeff,openings=len(la),hazards=len(opt),latent_replay_max=delta,timing_replay_max=err,online_shape_replays=precision_checks))
    norms={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None and (n.startswith(('prior.','route_attention.','ref.')))}
    raw=float(torch.nn.utils.clip_grad_norm_(m.return_params(),1.));optimizer.step();end.record();end.synchronize();gpu_seconds=start.elapsed_time(end)/1000;wall_seconds=time.monotonic()-started
    assert norms['prior.weight']>0
    if m.geometric:assert norms['ref.2.weight']>0 and norms['route_attention.in_proj_weight']>0
    # Replay exact acquired image features, proprioception, goal and z. No return-tuned parameter
    # may change the native ordered motor conditional on the same stochastic action.
    v,q,g,win,z,before,old_mean=next(x['anchor'] for x in trajectories if 'anchor' in x)
    # Form the deterministic context in the same FP32 used by online inference.
    with torch.inference_mode():
        motor=m.states(win,route=False) if m.geometric else None
        with torch.autocast('cuda',dtype=torch.bfloat16):after=m.plan(v,q,g,motor,z).clamp(-1,1)
        drift=float((before-after).abs().max());assert drift==0.,('conditional action changed',drift)
        if m.geometric:
            final_mean=m.mean(win,m.states(win,route=True))
            mean_change=float((final_mean-old_mean).abs().max())
            assert mean_change>0
        else:mean_change=None
    
    return dict(episode_terms=summary,loss=objective,gradient_norm=raw,component_norms=norms,conditional_action_drift=drift,anchor_latent_mean_change=mean_change,return_update_gpu_seconds=gpu_seconds,return_update_wall_seconds=wall_seconds)
