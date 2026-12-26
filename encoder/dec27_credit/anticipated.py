"""Does a causal prediction error tell us which destination refresh will lower motor error?"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from latent import extract,prep,Router,val_loss,SEEDS
from dense_train import setup
from dense_model import probabilities,choose


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Linear(271+256,96)
        self.temporal=nn.GRU(96,96,batch_first=True)
        self.change=nn.Linear(96,264)

    def forward(self,x,g):
        tokens=torch.cat([x,g[:,None].expand(-1,x.shape[1],-1)],dim=2)
        return self.change(self.temporal(self.features(tokens).tanh())[0])


class SurpriseRouter(Router):
    def __init__(self,mode,extra):
        super().__init__(mode,True)
        self.inputs=nn.Linear(271+extra,64)


def data(action):
    spec=json.loads((action/'cache/manifest.json').read_text())['splits']
    roots=setup(action)
    def get(split,n):
        rows=spec[split]
        selected=[r for t in sorted({r['task'] for r in rows}) for r in sorted((r for r in rows if r['task']==t),key=lambda r:r['id'])[:n]]
        return extract(*roots,action,selected)
    tr=get('train',12);va=get('validation',4)
    stats=(tr[0].float().mean((0,1)),tr[0].float().std((0,1)).clamp_min(.01),tr[1].float().mean(0),tr[1].float().std(0).clamp_min(.01))
    return prep(tr,stats),prep(va,stats),lambda:prep(get('unseen',10000),stats),stats


def inputs(net,x,g):
    with torch.no_grad():
        pred=torch.cat([net(x[i:i+128],g[i:i+128]) for i in range(0,len(x),128)])
        error=x[:,4:,:264]-x[:,:-4,:264]-pred[:,:-4]
        residual=F.pad(error,(0,0,4,0))
    return torch.cat([x,residual],2),error


def main(action,out):
    torch.set_num_threads(1);out.mkdir(exist_ok=True,parents=True)
    tr,va,get_test,stats=data(action)
    x,g,c,_,_=tr;vx,vg,vc,vt,_=va
    torch.manual_seed(17);rng=np.random.default_rng(17)
    pred=Forecast().cuda();opt=torch.optim.AdamW(pred.parameters(),lr=.001)
    for _ in range(500):
        i=rng.integers(len(x),size=64)
        predicted=pred(x[i],g[i])[:,:-4]
        loss=F.smooth_l1_loss(predicted,x[i,4:,:264]-x[i,:-4,:264])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    torch.save(dict(weights=pred.cpu().state_dict(),normalization=stats),out/'predictor.pt');pred.cuda().eval()
    x,_=inputs(pred,x,g);vx,_=inputs(pred,vx,vg)
    for mode in ['scalar','signed','direct']:
        saved=[];votes=[]
        for seed in SEEDS:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            router=SurpriseRouter(mode,264).cuda()
            opt=torch.optim.AdamW(router.parameters(),lr=.001,weight_decay=.003)
            for _ in range(350):
                i=rng.integers(len(x),size=64);logit=router(x[i],g[i])
                val=(probabilities(logit)*(c[i]-c[i].mean(1,keepdim=True))).sum(1).mean()*100+.005*logit.square().mean()
                opt.zero_grad(set_to_none=True);val.backward();nn.utils.clip_grad_norm_(router.parameters(),1);opt.step()
            with torch.no_grad():votes.append(router(vx,vg).cpu())
            saved.append({k:v.detach().cpu() for k,v in router.state_dict().items()})
        avg=torch.stack(votes).mean(0)
        th=min(np.linspace(-3,3,61),key=lambda th:(val_loss(vc.cpu().numpy(),(choose(avg,th)-5).numpy(),vt),abs(th)))
        torch.save(dict(weights=saved,threshold=float(th)),out/(mode+'.pt'))
    from hashlib import sha256
    (out/'lock.json').write_text(json.dumps({f.name:sha256(f.read_bytes()).hexdigest() for f in out.glob('*.pt')}))
    evaluate(get_test(),pred,out)


def evaluate(test,pred,out):
    tx,tg,tc,task,ids=test
    # Avoid materializing a ~500 MB batch of joined test tokens on the shared device.
    scores={};forecast_error=[];persist_error=[]
    with torch.no_grad():
        for mode in ['scalar','signed','direct']:
            ck=torch.load(out/(mode+'.pt'),weights_only=True)
            bank=[]
            for w in ck['weights']:
                net=SurpriseRouter(mode,264).cuda().eval();net.load_state_dict(w);bank.append(net)
            pieces=[]
            for start in range(0,len(tx),128):
                xx,gg=tx[start:start+128],tg[start:start+128]
                augmented,error=inputs(pred,xx,gg)
                if mode=='signed':
                    forecast_error.extend(error.abs().mean((1,2)).cpu().tolist())
                    persist_error.extend((xx[:,4:,:264]-xx[:,:-4,:264]).abs().mean((1,2)).cpu().tolist())
                pieces.append(choose(torch.stack([net(augmented,gg) for net in bank]).mean(0),ck['threshold']).cpu()-5)
            scores[mode]=torch.cat(pieces).numpy()
    curve=tc.cpu().numpy()
    arms={k:float(val_loss(curve,v,task)) for k,v in scores.items()}
    arms['fixed10']=float(val_loss(curve,np.full(len(task),5),task))
    np.savez_compressed(out/'decisions.npz',ids=ids,task=task,cost=curve,**scores)
    result=dict(windows=len(task),arms=arms,normalized_forecast_mae=np.mean(forecast_error),normalized_persistence_mae=np.mean(persist_error))
    (out/'report.json').write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--score-only',action='store_true');a=p.parse_args()
    if a.score_only:
        ck=torch.load(a.out/'predictor.pt',weights_only=True)
        pred=Forecast().cuda().eval();pred.load_state_dict(ck['weights'])
        meta=json.loads((a.action/'cache/manifest.json').read_text())['splits']['unseen']
        rows=sorted(meta,key=lambda r:(r['task'],r['id']))
        evaluate(prep(extract(*setup(a.action),a.action,rows),ck['normalization']),pred,a.out)
    else:main(a.action,a.out)
