"""Independent path enumeration, end-to-end boundary derivatives and causal deployment parity."""
import io,json,sys
import numpy as np
import torch
import torch.nn.functional as F
from bank import Bank
from model import HISTORY,PixelPolicy
from objective import renewal
from storage import get


class Table:
    def __init__(self,z):self.z=z;self.query_price=0.
    def logit(self,h,index,age,plan):return self.z.reshape(-1,17)


def dp(z,e):
    l=len(e);h=e.new_zeros(1,l+11,1);p=e.new_zeros(1,l,20,7)
    cost,calls,_,_,_=renewal(Table(z),h,p,e[None]);return torch.stack((cost[0],calls[0]))


def enumerate_paths(z,e):
    # Visit every valid segmented trajectory; sum path probabilities times realized cost and call count.
    results=[];l=len(e);one=z.new_tensor(1.);zero=z.new_tensor(0.)
    def segment(start,prob,cost,calls):
        for age in range(min(21,l-start+1)):
            if start+age==l:
                results.append(torch.stack((prob*cost/l,prob*calls,prob)));return
            if age==20:
                segment(start+age,prob,cost,calls+1);return
            if age>=3:
                launch=z[start,age-3].sigmoid()
                segment(start+age,prob*launch,cost,calls+1);prob=prob*(1-launch)
            cost=cost+e[start,age]
    segment(0,one,zero,one);v=torch.stack(results).sum(0);return v,len(results)


def algebra():
    torch.manual_seed(946);l=14;z=torch.randn(l,17,dtype=torch.double,requires_grad=True);e=torch.rand(l,20,dtype=torch.double,requires_grad=True)
    got=dp(z,e);want,n=enumerate_paths(z,e);g=torch.autograd.grad(got@z.new_tensor([1.,.17]),(z,e),retain_graph=True)
    target=torch.autograd.grad(want[:2]@z.new_tensor([1.,.17]),(z,e));ge=[float((a-b).abs().max())for a,b in zip(g,target)]
    assert max(ge)<1e-9 and (got-want[:2]).abs().max()<1e-9 and abs(float(want[2])-1)<1e-12
    limits=[float(dp(torch.full((41,17),v,dtype=torch.double),torch.ones(41,20,dtype=torch.double))[1])for v in (-80.,80.)]
    assert limits==[3.,14.]
    return dict(enumerated_paths=n,source_horizon=l,probability_mass=float(want[2].detach()),matrix=got.detach().tolist(),exhaustive=want[:2].detach().tolist(),max_logit_gradient_error=ge[0],max_expert_cost_gradient_error=ge[1],age_limit_calls_on_41_controls=limits)


def gradients(mode,bank):
    name=f'models/{mode}_11_2400.pt';p=PixelPolicy.load(io.BytesIO(get(name)));m=p.model
    rng=torch.Generator(device='cuda').manual_seed(748);ix=bank.draw('train',4,rng);hist,truth=bank.batch(ix);h=m.encode(*hist);pred=m.forecasts(h[:,HISTORY-1:]);want=m.norm('a',truth)
    err=F.smooth_l1_loss(pred[...,:6],want[...,:6],reduction='none',beta=.2).mean(-1)+.35*F.binary_cross_entropy_with_logits(pred[...,6],(truth[...,6]>0).float(),reduction='none')
    cost,_,_,_,_=renewal(m,h,m.native(pred).detach(),err.detach());cost.mean().backward()
    names=['camera.patch.weight','camera.blocks.0.qkv.weight','camera.blocks.1.qkv.weight','camera.global_head.2.weight','camera.spatial_head.weight','qkv.weight','path.0.weight','direction.weight','motor.0.weight'];pars=dict(m.named_parameters());norms={n:0. if pars[n].grad is None else float(pars[n].grad.norm())for n in names}
    assert all(0<v<1000 for n,v in norms.items()if not n.startswith('motor')) and norms['motor.0.weight']==0
    return dict(checkpoint=name,source_window_starts=ix.tolist(),mean_expected_ordered_cost=float(cost.mean().detach()),isolated_boundary_grad_l2=norms)


@torch.inference_mode()
def causality(bank):
    pol=PixelPolicy.load(io.BytesIO(get('models/turn_11_2400.pt')));m=pol.model;r=bank.valid[0];t=torch.arange(r['begin'],r['begin']+r['length'],device='cuda');rgb=bank.rgb(t);q=bank.q[t];prev=bank.previous(t);lang=bank.text[r['task']]
    f,w=m.frame_tokens(rgb[:,0],rgb[:,1]);h=m.encode_tokens(f[None],w[None],q[None],prev[None],lang[None]);plan=m.native(m.forecasts(h[0]));last=None;cuts=[];hd=[];ad=[];sc=[];livecuts=[]
    live=PixelPolicy(m,'cuda');pert_count=0
    for i in range(len(t)):
        age=0 if last is None else i-last;score=None
        if last is None or age==20:cut=True
        elif age<3:cut=False
        else:
            arg=torch.tensor([[i]],device='cuda');score=float(m.logit(h,arg,torch.full_like(arg,age),plan[last][None]));cut=score>float(m.threshold)
        if cut:last=i;cuts.append(i)
        a,info=pol.step_tokens(f[i],w[i],q[i],prev[i],lang,i);hd.append(np.max(np.abs(h[0,i].cpu().numpy()-info['state'])));ad.append(np.max(np.abs(a-plan[last,i-last].cpu().numpy())))
        if score is not None:sc.append(abs(score-info['utility']))
        livea,liveinfo=live.step(rgb[i,0].cpu().numpy(),rgb[i,1].cpu().numpy(),q[i],prev[i],lang,i)
        if liveinfo['start']:livecuts.append(i)
        if i==15:
            ff=f.clone();ww=w.clone();qq=q.clone();pp=prev.clone();ff[i+1:]=0;ww[i+1:]=99;qq[i+1:]=-9;pp[i+1:]=8
            changed=m.encode_tokens(ff[None],ww[None],qq[None],pp[None],lang[None]);pert_count=int((changed[:,:i+1]!=h[:,:i+1]).sum());assert pert_count==0
    assert max(hd)<.001 and max(ad)<.001 and max(sc,default=0)<.001
    return dict(episode=r['id'],task=r['task'],ticks=len(t),cached_offline_launch=cuts,raw_live_launch=livecuts,first_differing_ordinal=next((j for j,(a,b)in enumerate(zip(cuts,livecuts))if a!=b),None),max_state_delta_same_inputs=float(max(hd)),max_action_delta_same_inputs=float(max(ad)),max_utility_delta_same_inputs=float(max(sc)),past_coordinates_changed_after_future_intervention=pert_count,intervals=np.diff(cuts).tolist())


if __name__=='__main__':
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');b=Bank()
    print(json.dumps(dict(renewal=algebra(),boundaries={k:gradients(k,b)for k in ('turn','direct')},stream=causality(b)),indent=2))
