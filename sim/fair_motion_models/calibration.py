"""Use every held-out source demonstration to match free-running query rate."""
import numpy as np
import torch
from model import HISTORY,MIN_AGE,MAX_AGE


@torch.inference_mode()
def calibrate(m,bank):
    m.eval();schedules=[];preds=[];truths=[]
    for row in bank.valid:
        n=row['length'];ix=torch.arange(row['begin'],row['begin']+n,device='cuda')
        # Frame-local features may be batched and temporal attention never crosses this episode.
        local=[]
        for sub in ix.split(80):
            rgb=bank.rgb(sub);local.append(m.frame_tokens(rgb[:,0],rgb[:,1]))
        a,b=(torch.cat([v[i]for v in local])[None] for i in (0,1))
        h=m.encode_tokens(a,b,bank.q[ix][None],bank.previous(ix)[None],bank.text[row['task']][None])[0]
        plan=m.native(m.forecasts(h));preds.append(plan.cpu().numpy());truths.append(bank.a[ix].cpu().numpy())
        if m.mode not in ('direct','turn'):continue
        table=torch.zeros(n,MAX_AGE+1,device='cuda')
        for sub in torch.arange(n,device='cuda').split(80):
            age=torch.arange(MIN_AGE,MAX_AGE,device='cuda')[None].expand(len(sub),-1)
            paths=h[(sub[:,None]+torch.arange(1-HISTORY,1,device='cuda')).clamp_min(0)]
            width=age.shape[1]
            real=paths[:,None].expand(-1,width,-1,-1).reshape(-1,HISTORY,h.shape[-1])
            prior=plan[(sub[:,None]-age).clamp_min(0)].reshape(-1,20,7)
            ages=age.reshape(-1,1)
            score=m.logit(real,torch.full_like(ages,HISTORY-1),ages,prior)
            table[sub[:,None],age]=score.reshape_as(age)
        schedules.append(table.cpu().numpy())
    target=sum((len(y)+9)//10 for y in truths)
    threshold=0.;calls=target;all_origins=[]
    if schedules:
        flat=np.concatenate([s[:,MIN_AGE:MAX_AGE].reshape(-1)for s in schedules])
        thresholds=np.unique(np.r_[np.quantile(flat,np.linspace(0,1,257)),0.,-1e4,1e4])
        def count(ts,collect=False):
            counts=np.zeros(len(ts),dtype='i8');result=[]
            for scores in schedules:
                last=np.zeros(len(ts),dtype='i8');counts+=1;origins=[0]
                for t in range(1,len(scores)):
                    age=t-last
                    cut=(age==20)|((age>=MIN_AGE)&(scores[t,age]>ts))
                    counts+=cut;last[cut]=t
                    if collect:origins.append(int(last[0]))
                if collect:result.append(np.asarray(origins))
            return counts,result
        counts,_=count(thresholds)
        win=min(range(len(thresholds)),key=lambda i:(abs(int(counts[i])-target),abs(float(thresholds[i])),float(thresholds[i])))
        # Reapply the actual float32 threshold that is serialized in the checkpoint.
        threshold=float(np.float32(thresholds[win]));cc,all_origins=count(np.array([threshold]),True);calls=int(cc[0])
        m.threshold.fill_(threshold)
    else:all_origins=[np.arange(len(y))//10*10 for y in truths]
    sums=np.zeros(4);n=0;lengths=[]
    for y,p,origin in zip(truths,preds,all_origins):
        t=np.arange(len(y));u=p[origin,t-origin];f=p[t//10*10,t%10]
        lengths.extend(np.diff(np.flatnonzero(t==origin)).tolist())
        sums+=np.array([abs(u[:,:6]-y[:,:6]).mean(-1).sum(),(u[:,6]==y[:,6]).sum(),
                        abs(f[:,:6]-y[:,:6]).mean(-1).sum(),(f[:,6]==y[:,6]).sum()]);n+=len(t)
    assert min(lengths)>=3 and max(lengths)<=20 and n==17438
    return dict(threshold=threshold,episodes=len(truths),ticks=n,calls=calls,fixed_calls=target,actual_plan_interval=float(np.mean(lengths)),
                length_hist=np.bincount(lengths,minlength=21).tolist(),arm_mae=sums[0]/n,jaw_accuracy=sums[1]/n,
                fixed_same_motor_mae=sums[2]/n,fixed_same_motor_jaw=sums[3]/n)
