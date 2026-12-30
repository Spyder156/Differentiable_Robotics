"""Exact expected imitation and query cost of a free finite-horizon renewal policy."""
import torch
import torch.nn.functional as F
from model import HISTORY,HORIZON,MIN_AGE,MAX_AGE
from bank import LENGTH

def renewal(m,h,plan,error):
    b,l,_=error.shape;device=h.device
    starts=torch.arange(l,device=device)
    # Extract 4 earlier and up to 19 later mixed states for each hypothetical current plan.
    indices=(starts[:,None]+HISTORY-1+torch.arange(-4,MAX_AGE,device=device)).clamp(0,h.shape[1]-1)
    feats=h[:,indices].reshape(b*l,4+MAX_AGE,-1)
    age=torch.arange(MIN_AGE,MAX_AGE,device=device)[None].expand(b*l,-1)
    z=m.logit(feats,age+4,age,plan.detach().reshape(b*l,20,7)).reshape(b,l,-1)
    p=z.sigmoid()
    hazards=torch.cat((torch.zeros_like(error[:,:,:MIN_AGE]),p),-1)
    alive=(1-hazards).cumprod(-1)
    first=torch.ones_like(error[:,:,:1])
    stop=torch.cat((first,alive),-1)*torch.cat((hazards,first),-1)
    absolute=starts[:,None]+torch.arange(21,device=device)[None]
    valid=absolute<l
    transitions=error.new_zeros(b,l,l)
    transitions.scatter_add_(2,absolute.clamp(max=l-1)[None].expand(b,-1,-1),stop*valid)
    rhs=torch.stack(((alive*error*valid[:,:20]).sum(-1),torch.ones_like(error[:,:,0])),-1)
    matrix=torch.eye(l,device=device)[None]-transitions
    # The recurrence V(s)=local(s)+sum_e P(e|s)V(e) is triangular because every next plan begins later.
    total=torch.linalg.solve_triangular(matrix,rhs,upper=True,unitriangular=True)
    cost=total[:,0,0]/l;count=total[:,0,1]
    with torch.no_grad():
        value=total[:,:,0]+m.query_price*total[:,:,1]
        vn=F.pad(value,(0,1))
        targets=[]
        continuation=vn[:,(starts+MAX_AGE).clamp_max(l)]
        for j in range(MAX_AGE-1,MIN_AGE-1,-1):
            time=starts+j;g=vn[:,time.clamp_max(l)]
            cont=(error[:,:,j]+continuation)*(time<l)
            targets.append((cont-g).clamp(-10,10))
            hstop=hazards[:,:,j]
            continuation=hstop*g+(1-hstop)*cont
        advantage=torch.stack(targets[::-1],-1)
        mask=valid[:,MIN_AGE:MAX_AGE]
    calibration=(F.binary_cross_entropy_with_logits(z,(advantage/.12).sigmoid(),reduction='none')*mask).sum()/(b*mask.sum())
    return cost,count,calibration,z,transitions


def objective(m,bank,idx,stochastic=True):
    history,truth=bank.batch(idx);h=m.encode(*history);s=h[:,HISTORY-1:]
    pred=m.forecasts(s)
    wanted=m.norm('a',truth)
    def error(y):
        arm=F.smooth_l1_loss(y[...,:6].float(),wanted[...,:6],reduction='none',beta=.2).mean(-1)
        jaw=F.binary_cross_entropy_with_logits(y[...,6].float(),(truth[...,6]>0).float(),reduction='none')
        return arm+.35*jaw
    err=error(pred);aux=err.mean()
    native=m.native(pred);b,l,_=err.shape
    if m.mode in ('fixed','conventional'):
        fixed_cost=err[:,::10,:10].mean()
        loss=fixed_cost+.55*aux
        if m.mode=='conventional' and stochastic:
            post,kl=m.conventional(s,truth);loss=loss+.5*error(post).mean()+.04*kl
        return loss,dict(action_cost=fixed_cost.detach(),expected_calls=err.new_tensor(l//10),aux=aux.detach())
    cost,count,calibration,_,_=renewal(m,h,native,err)
    target=l/10;rate=(count.mean()-target)/target
    loss=cost.mean()+.55*aux+m.query_price.detach()*count.mean()/l+.09*rate.square()+.16*calibration
    return loss,dict(action_cost=cost.mean().detach(),expected_calls=count.mean().detach(),aux=aux.detach())
