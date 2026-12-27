"""Measure the old-policy batch approximation and check singleton reconstruction on actual source steps."""
from pathlib import Path
import numpy as np
import torch

from joint import System
from policy import H,K
from reward_fit import Replay,forward
from reward_source import SIGMA
from train_actor import ROOT,atomic,digest,language


def stats(values):
    v=np.concatenate(values)
    return dict(n=len(v),mean=float(v.mean()),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),maximum=float(v.max()))


@torch.inference_mode()
def single(net,replay,index,lang,threshold):
    first,end,start,task,*_=map(int,replay.ix[index].tolist());last=min(end,start+K-1)
    history=[];clock_errors=[];arm_errors=[]
    for t in range(start-H+1,last+1):
        i=max(first,t);d=replay.d
        z=net.image(d['raw'][i:i+1].float()).half().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            c=net.actor.observe(z[:,None],d['q'][i:i+1,None],d['prev'][i:i+1,None],lang[task:task+1])[0,0].float()
        history.append(c)
        if t<start:continue
        if bool(torch.isfinite(d['haz'][i])):
            logit=net.clock(torch.stack(history[H-1:])[None])[0,-1]-threshold
            clock_errors.append(abs(float(logit.sigmoid())-float(d['haz'][i])))
        if bool(d['taken'][i]):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                command,_,_=net.actor.plan(torch.stack(history[-H:])[None])
            plan=net.actor.native(command.float())[0,:,:6];at=t
        arm_errors.append(float((plan[t-at]-d['oldmu'][i]).abs().max()))
    return dict(block=index,max_probability_error=max(clock_errors,default=0.),max_command_error=max(arm_errors))


@torch.inference_mode()
def audit(root,seed):
    prior=root/'joint'/f'joint_{seed}.pt';state=torch.load(prior,weights_only=True)
    net=System('joint').cuda().eval();net.load_state_dict(state['weights']);th=state['threshold']
    r=Replay(root,seed,digest(prior));lang=language(root);ids=torch.arange(len(r),device='cuda')
    sigma=torch.tensor(SIGMA,device='cuda')
    prob=[];arm=[];scaled=[];gate_flip=0;saturated=0;worst_gate=(-1.,0);worst_arm=(-1.,0)
    for ix in ids.split(40):
        b=r.batch(ix,lang);logit,mu,_=forward(net,b,th,False);gate=b['eligible'];valid=b['valid']
        p=logit.sigmoid();p0=b['oldlogit'].sigmoid();dp=(p-p0).abs();du=(mu-b['oldmu']).abs()
        if gate.any():prob.append(dp[gate].cpu().numpy())
        arm.append(du[valid].flatten().cpu().numpy());scaled.append((du/sigma)[valid].flatten().cpu().numpy())
        gate_flip+=int(((p>.5)!=(p0>.5))[gate].sum());saturated+=int(((p0<.00002)|(p0>.99998))[gate].sum())
        g=dp.masked_fill(~gate,0).amax(1);u=du.masked_fill(~valid[:,:,None],0).amax((1,2))
        i=int(g.argmax());j=int(u.argmax())
        worst_gate=max(worst_gate,(float(g[i]),int(ix[i])));worst_arm=max(worst_arm,(float(u[j]),int(ix[j])))
    selected=sorted(set([0,len(r)//2,len(r)-1,worst_gate[1],worst_arm[1]]))
    return dict(seed=seed,batched_clock_probability_abs=stats(prob),batched_native_command_abs=stats(arm),
        batched_command_delta_in_sampling_sd=stats(scaled),threshold_side_changes=gate_flip,near_saturated_hazards=saturated,
        reference_probability_clamp=1e-5,singleton_checks=[single(net,r,i,lang,th) for i in selected])


if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    for seed in (11,22):
        result=audit(ROOT,seed);atomic(ROOT/'reward'/f'numeric_{seed}.json',result);print(result,flush=True)
