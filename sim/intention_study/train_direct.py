"""Separate bets on direct open-loop action and direct observed token-conditioned action."""
import hashlib,time
import numpy as np
import torch
from torch.nn import functional as F
from direct_motor import DirectMotor
from train import R,Bank,BATCH,WARM,FIRST,LAST,HORIZON,per_tick,segments,stop_probs,chosen,write,sha

def predict(m,raw):
    z=m.mix(raw)[:,WARM:];b=len(z);dev=z.device
    s=torch.tensor([0,*range(FIRST,LAST+1)],device=dev)
    tick=torch.arange(HORIZON,device=dev)
    age=(tick[None]-s[:,None]).clamp(0,HORIZON-1)
    opened=z[:,s];token=m.issue_token(opened)
    actual=z[:,None] if m.kind=='intention' else opened[:,:,None]
    y=m.direct(token[:,:,None],actual,age)
    cand=torch.arange(FIRST,LAST,device=dev)
    tr=z[:,cand[:,None]+torch.tensor([-4,-2,0],device=dev)]
    scores=m.energy(tr,token[:,:1].expand(-1,len(cand),-1))
    return y,scores

@torch.no_grad()
def validate(m,bank):
    ids=bank.ids['validation'];parts=[];scores=[]
    for begin in range(0,len(ids),64):
        raw,_,a=bank.batch(ids[begin:begin+64]);y,s=predict(m,raw);scores.append(s);n=m.native(y)
        parts.append(torch.stack((segments((n[...,:6]-a[:,None,:,:6]).abs().mean(-1)),segments(((n[...,6]>0)!=(a[:,None,:,6]>0)).float())),dim=-1))
    logits=torch.cat(scores);errs=torch.cat(parts);rng=torch.quantile(logits.flatten(),torch.linspace(.01,.995,151,device='cuda'))
    ix=min(range(len(rng)),key=lambda j:abs(float(chosen(logits,rng[j]).float().mean()+FIRST-10)))
    m.threshold.copy_(rng[ix]);cut=chosen(logits,m.threshold)
    out=dict(threshold=float(m.threshold),mean_split=float(cut.float().mean()+FIRST),rows=len(ids))
    for mode,c in [('fixed',torch.full_like(cut,10-FIRST)),('geometry',cut)]:
        err=errs[torch.arange(len(c),device='cuda'),c].cpu().numpy()
        out[mode]={str(t):err[bank.task[ids]==t].mean(0).tolist() for t in np.unique(bank.task[ids])}
    avg=np.mean([p for k in ('fixed','geometry') for p in out[k].values()],0)
    out['mean_arm']=float(avg[0]);out['mean_jaw']=float(avg[1])
    out['criterion']=float(avg[0]+.15*avg[1])
    return out

def fit(kind,bank):
    seed=11;torch.manual_seed(seed)
    m=DirectMotor.from_parent(R/'inputs/fixed_11_9600.pt',kind).cuda()
    outputs=[m.tok.weight,m.tok.bias,m.norm.weight,m.norm.bias,m.slot_weight,m.slot_bias]
    ids={id(p) for p in outputs}
    new=[p for p in m.parameters() if p.requires_grad and id(p) not in ids]
    opt=torch.optim.AdamW([{'params':new,'lr':.00030},{'params':outputs,'lr':.00010}],weight_decay=.001)
    rng=np.random.default_rng(9300+seed);draw=hashlib.sha256();start=time.monotonic();audit={}
    receipts={};out=R/'direct';out.mkdir(exist_ok=True)
    for step in range(1,5401):
        idx=rng.choice(bank.ids['train'],BATCH,replace=False);draw.update(idx.tobytes());clean,shift,a=bank.batch(idx)
        mask=torch.as_tensor((np.arange(BATCH)+step)%8==0,device='cuda')
        raw=torch.where(mask[:,None,None],shift,clean)
        y,log=predict(m,raw);c=segments(per_tick(m,y,a));loss=(c[:,10-FIRST].mean()+(c*stop_probs(log)).sum(1).mean())*.5
        if step==1:
            with torch.no_grad():
                z=m.mix(raw)[:,WARM];p=m.parent.forecasts(z);tok,issued=m.open(z)
                audit['parent_error']=float((p-issued).abs().max())
                age=torch.zeros(len(p),dtype=torch.long,device='cuda')
                audit['queue_corruption_error']=float((m.execute(tok,z,age,p)-m.execute(tok,z,age,torch.zeros_like(p))).abs().max())
                assert audit['parent_error']<1e-5 and audit['queue_corruption_error']==0,audit
        opt.zero_grad(set_to_none=True);loss.backward()
        if step==2:
            for name,param in [('observation',m.obs.weight),('issuer',m.issue[-1].weight),('direction',m.reference.weight),('slot',m.slot_weight),('motion',m.motion[-1].weight)]:
                audit[name]=float(param.grad.norm());assert audit[name]>0
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if step in (1800,5400):
            val=validate(m,bank);p=out/f'{kind}_{seed}_{step}.pt';t=p.with_suffix('.part')
            torch.save(dict(kind=kind,seed=seed,updates=step,state=m.state_dict()),t);t.replace(p)
            rec=dict(weights=sha(p),sha256=sha(p),seed=seed,kind=kind,step=step,validation=val,gradients=audit,draw_sha256=draw.hexdigest(),seconds=time.monotonic()-start)
            write(p.with_suffix('.json'),rec);receipts[step]=rec;print('DIRECT',kind,step,val['criterion'],flush=True)
    return receipts

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    bank=Bank();r={k:fit(k,bank) for k in ('command','intention')}
    for n in (1800,5400):assert r['command'][n]['draw_sha256']==r['intention'][n]['draw_sha256']
    best=min((1800,5400),key=lambda n:np.mean([r[k][n]['validation']['criterion'] for k in r]))
    write(R/'direct/selected.json',dict(seed=11,common_budget=best,sha256={k:r[k][best]['weights'] for k in r},criterion='mean validation arm MAE plus .15 * jaw error, averaged over instructions, readouts and schedulers'))
if __name__=='__main__':main()
