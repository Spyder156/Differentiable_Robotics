"""Differentiate the terminal payoff through both actual token and sampled renewal hazards."""
import numpy as np
import torch
from torch.nn import functional as F
from return_native import fingerprint
from return_update import vector_norm


def update(issuer,optimizer,rows,sigma,device):
    records=[];advantages=[];part=[];pairs=[];init=[];phases=[]
    for case in sorted({key[0] for key in rows}):
        rs=[rows[case,k] for k in range(2)];hits=[int(r['goal']) for r in rs]
        pairs.append([case,*hits]);init.append([case,*np.equal(rs[0]['start'],rs[1]['start']).tolist()])
        for j,r in enumerate(rs):
            diff=hits[j]-hits[1-j];records.append(r)
            advantages.extend([diff]*len(r['launch']));part.extend([diff]*len(r['candidate']))
            phases.extend((r['launch'][r['launch']%20!=0]%20).tolist())
    def take(key):
        return torch.as_tensor(np.concatenate([r[key] for r in records]),dtype=torch.float32,device=device)
    h,old,draw=take('history'),take('mean'),take('token')
    hc,held,before_logit,events=take('h9'),take('held'),take('old_logit'),take('event')
    mu=issuer(h);logits=issuer.logits(hc,held)
    mean_diff=float((mu-old).abs().max().detach());logit_diff=float((logits-before_logit).abs().max().detach())
    assert mean_diff<1.5e-4 and logit_diff<2e-4,(mean_diff,logit_diff)
    adv=torch.tensor(advantages,dtype=torch.float,device=device)
    cad=torch.tensor(part,dtype=torch.float,device=device)
    delta=(mu-old)/sigma;eps=(draw-old)/sigma
    t_loss=-(adv*(eps*delta-.5*delta.square()).sum(-1)).sum()/(len(rows)*30)
    # Includes every observed nonforced continue and open with its true Bernoulli probability.
    h_loss=(cad*F.binary_cross_entropy_with_logits(logits,events,reduction='none')).sum()/(len(rows)*30)
    direct=torch.autograd.grad(h_loss,logits,retain_graph=True)[0]
    deriv_error=float((direct-cad*(logits.sigmoid()-events)/(len(rows)*30)).abs().max().detach())
    t_params=list(issuer.motion.parameters())
    def derivatives(loss):
        return vector_norm(g for g in torch.autograd.grad(loss,t_params,retain_graph=True,allow_unused=True) if g is not None)
    t_deriv=derivatives(t_loss);h_deriv=derivatives(h_loss)
    optimizer.zero_grad(set_to_none=True);(t_loss+h_loss).backward()
    gs={k:vector_norm(p.grad for p in getattr(issuer,k).parameters() if p.grad is not None)
        for k in ('motion','issue','plan_view','path','reference')}
    assert deriv_error<1e-5 and np.isfinite(list(gs.values())).all()
    old_param={k:v.detach().clone() for k,v in issuer.named_parameters()}
    alpha=kl=gate_kl=0.
    if sum(gs.values()):
        torch.nn.utils.clip_grad_norm_(issuer.parameters(),1.)
        optimizer.step()
        cand={k:v.detach().clone() for k,v in issuer.named_parameters()}
        with torch.no_grad():
            for i in range(8):
                a=2**(-i)
                for k,v in issuer.named_parameters():v.copy_(torch.lerp(old_param[k],cand[k],a))
                diff=issuer(h)-mu.detach()
                tk=float(diff.square().sum(-1).mean()/(2*sigma*sigma))
                after=issuer.logits(hc,held);p0=logits.detach().sigmoid()
                hk=float((F.binary_cross_entropy_with_logits(after,p0,reduction='none')-F.binary_cross_entropy_with_logits(logits.detach(),p0,reduction='none')).mean())
                if tk<=.08 and hk<=.02:
                    alpha,kl,gate_kl=a,tk,hk;break
            if not alpha:
                for k,v in issuer.named_parameters():v.copy_(old_param[k])
    return dict(issuer=fingerprint(issuer),pairs=pairs,initial_equal=init,source_goals=sum(y+z for _,y,z in pairs),
       discordant=sum(y!=z for _,y,z in pairs),token_gradient_into_motion=t_deriv,hazard_gradient_into_motion=h_deriv,
       gradient=gs,displacement={k:vector_norm(v-old_param[n] for n,v in issuer.named_parameters() if n.startswith(k+'.')) for k in gs},
       alpha=alpha,token_kl=kl,hazard_kl=gate_kl,queried=len(adv),sampled_hazards=len(cad),sampled_open=int(events.sum()),
       sampled_continue=int(len(cad)-events.sum()),mean_hazard_probability=float(logits.detach().sigmoid().mean()),
       mean_error=mean_diff,logit_error=logit_diff,bernoulli_score_derivative_error=deriv_error,second_phases=phases,
       steps=sum(int(r['steps']) for r in records),episodes=len(rows))
