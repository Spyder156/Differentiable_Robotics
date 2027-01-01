"""A Monte Carlo policy-gradient step; keep the native transition and executor fixed."""
import numpy as np
import torch

from return_demo import imitation_loss
from return_native import fingerprint


def vector_norm(vs):
    return sum(float(v.detach().float().square().sum()) for v in vs)**.5


def train_step(issuer,optimizer,probe,sigma,loss):
    before={n:p.detach().clone() for n,p in issuer.named_parameters()}
    with torch.no_grad():old=issuer(probe).detach()
    optimizer.zero_grad(set_to_none=True);loss.backward()
    grad={k:vector_norm(p.grad for p in getattr(issuer,k).parameters() if p.grad is not None) for k in ('motion','issue')}
    if not all(np.isfinite(list(grad.values()))):raise ValueError('Non-finite native gradient')
    alpha,kl=0.,0.
    if sum(grad.values()):
        torch.nn.utils.clip_grad_norm_(issuer.parameters(),1.)
        optimizer.step()
        with torch.no_grad():
            candidates={n:p.detach().clone() for n,p in issuer.named_parameters()}
            for i in range(8):
                a=2**(-i)
                for n,p in issuer.named_parameters():p.copy_(torch.lerp(before[n],candidates[n],a))
                delta=issuer(probe)-old
                local=float(delta.square().sum(-1).mean()/(2*sigma*sigma))
                if local<=.08:
                    alpha,kl=a,local;break
            if not alpha:
                for n,p in issuer.named_parameters():p.copy_(before[n])
    moved={k:vector_norm(p-before[n] for n,p in issuer.named_parameters() if n.startswith(k+'.')) for k in ('motion','issue')}
    return dict(grad=grad,displacement=moved,alpha=alpha,kl=kl,issuer=fingerprint(issuer),objective=float(loss.detach()))


def update_pg(issuer,optimizer,rows,sigma,device):
    histories=[];means=[];draws=[];adv=[];equality=[];payoffs=[]
    for cid in sorted({k[0] for k in rows}):
        pair=[rows[cid,j] for j in range(2)]
        good=[int(r['goal']) for r in pair];payoffs.append([cid,*good])
        equality.append([cid,*np.equal(pair[0]['start'],pair[1]['start']).tolist()])
        for j,r in enumerate(pair):
            histories.append(r['history']);means.append(r['mean']);draws.append(r['token'])
            adv.extend([good[j]-good[1-j]]*len(r['launch']))
    def to(v):return torch.as_tensor(np.concatenate(v),dtype=torch.float,device=device)
    history=to(histories);old=to(means);sample=to(draws)
    advantage=torch.tensor(adv,dtype=torch.float,device=device)
    mu=issuer(history)
    parity=float((mu-old).abs().max().detach());assert parity<1.5e-4,parity
    gap=(mu-old)/sigma;noise=(sample-old)/sigma
    log_ratio=(noise*gap-.5*gap.square()).sum(-1)
    denom=30*len(rows)
    loss=-(advantage*log_ratio).sum()/denom
    (autograd,)=torch.autograd.grad(loss,mu,retain_graph=True)
    closed_form=advantage[:,None]*(mu-sample)/(denom*sigma*sigma)
    error=float((autograd-closed_form).abs().max().detach());assert error<1e-4
    stats=train_step(issuer,optimizer,history,sigma,loss)
    stats.update(mixer_input_windows=len(adv),recompute_linf=parity,gaussian_gradient_linf=error,normalized_noise_rms=float(noise.square().mean().sqrt()),
        episode_goals=payoffs,start_exact=equality,discordant=sum(p[1]!=p[2] for p in payoffs),source_goals=sum(p[1]+p[2] for p in payoffs),
        sampled_episodes=len(rows),steps=sum(int(r['steps']) for r in rows.values()))
    return stats


def update_bc(motor,issuer,optimizer,bank,rng,count,sigma,device):
    h,actions,ep,tick=bank.sample(rng,count,device)
    return dict(**train_step(issuer,optimizer,h[:,:5],sigma,imitation_loss(motor,issuer,h,actions)),
                expert_windows=count,expert_action_coordinates=count*10*7,episode_ids=ep,source_ticks=tick)
