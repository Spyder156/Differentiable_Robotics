"""Replay directly and geometrically timed motors under a causal running call allowance."""
import hashlib
import io
import json

import numpy as np
import torch

from bank import LANG
from demo_metrics import local_cost, origin_schedule, score_schedule
from demo_remote import packet, send
from model import HISTORY, MIN_AGE, MAX_AGE, PixelPolicy
from pixels import DESIGN, read


def quota(table, threshold):
    starts=[0];reasons=['initial']
    for t in range(1,len(table)):
        age=t-starts[-1];low=max(1,1+(t-8)//10);high=1+(t+8)//10
        if age >= MIN_AGE:
            cause=('deadline' if len(starts)<low else 'horizon' if age==MAX_AGE else 'selected' if len(starts)<high and table[t,age]>threshold else None)
            if cause:
                starts.append(t); reasons.append(cause)
        assert low<=len(starts)<=high and t-starts[-1]<MAX_AGE
    return np.asarray(starts),reasons


@torch.inference_mode()
def representation(m,z,q,prev,text):
    front=[];wrist=[]
    for k in range(0,len(q),32):
        pair=torch.from_numpy(z[k:k+32]).cuda();a,b=m.frame_tokens(pair[:,0],pair[:,1]);front.append(a);wrist.append(b)
    return m.encode_tokens(torch.cat(front)[None],torch.cat(wrist)[None],q[None],prev[None],text[None])[0]


@torch.inference_mode()
def utility(m,h,plan):
    table=np.zeros((len(h),21),'f')
    for t in torch.arange(len(h),device=h.device).split(48):
        age=torch.arange(MIN_AGE,MAX_AGE,device=h.device)[None].expand(len(t),-1)
        history=h[(t[:,None]+torch.arange(1-HISTORY,1,device=h.device)).clamp_min(0)]
        history=history[:,None].expand(-1,age.shape[1],-1,-1).reshape(-1,HISTORY,h.shape[-1]);ages=age.reshape(-1,1)
        queued=plan[(t[:,None]-age).clamp_min(0)].reshape(-1,20,7)
        score=m.logit(history,torch.full_like(ages,HISTORY-1),ages,queued)
        table[t.cpu().numpy()[:,None],age.cpu().numpy()]=score.reshape_as(age).cpu().numpy()
    return table


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(packet());models={}
    for name in ('direct','turn'):
        blob=packet();assert hashlib.sha256(blob).hexdigest()==cfg['weights'][name];models[name]=PixelPolicy.load(io.BytesIO(blob)).model;del blob
    spec=json.loads(DESIGN.read_text())['splits'];source={r['id']:r for key in ('validation','unseen')for r in spec[key]}
    with np.load(LANG)as z:lang=torch.from_numpy(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f')).cuda()
    results=[]
    for case in cfg['cases']:
        ep=case['episode'];src=source[ep];pixels,q,a=read(src);assert len(q)==case['ticks'] and src['task']==case['task']
        history={k:representation(m,pixels,torch.from_numpy(q).cuda(),torch.from_numpy(np.concatenate((a[:1]*0,a[:-1]))).cuda(),lang[case['task']])for k,m in models.items()}
        plans={k:m.native(m.forecasts(history[k]))for k,m in models.items()};errors={k:local_cost(a,p.cpu().numpy())for k,p in plans.items()}
        scores={};own={};reasons={};rows={}
        for k,m in models.items():
            for j,p in plans.items():scores[k,j]=utility(m,history[k],p)
            thr=float(m.threshold);own[k],reasons[k]=quota(scores[k,k],thr)
            natural=origin_schedule(scores[k,k],len(q),thr,True)
            assert natural.tolist()==cfg['natural'][k][str(ep)],(k,ep,natural.tolist())
        for j,(arm,jaw) in errors.items():
            rows['fixed/'+j]=score_schedule(arm,jaw,a,np.arange(0,len(q),10))
            for k,m in models.items():
                cross,cause=quota(scores[k,j],float(m.threshold));assert k!=j or np.array_equal(cross,own[k]);
                for label,starts,why in (('transplant',own[k],reasons[k]),('recipient',cross,cause)):
                    val=score_schedule(arm,jaw,a,starts);val['starts']=starts.tolist();val['reasons']=why;rows[f'{label}/{k}/{j}']=val
        results.append(dict(**case,results=rows))
    send('result.json',dict(seed=cfg['seed'],weights=cfg['weights'],rows=results))


if __name__=='__main__':main()
