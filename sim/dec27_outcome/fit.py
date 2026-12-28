"""Fit a causal projected signed turn to the future target-minus-distractor elevation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

MODES=('geometry','scalar','vision','proprio','width','blind')

def read(files):
    rows=[]
    for path in files:
        with np.load(path) as f:
            rows.append({k:f[k] for k in f.files})
    return rows

def batch(rows,mode,device):
    x=[];y=[];lift=[];meta=[]
    for r in rows:
        uv=r['uv']/128
        q=r['q'];prev=r['prev'];height=r['height']
        for goal in range(2):
            g=0 if mode=='blind' else goal
            tar,other,hand=uv[:,g],uv[:,1-g],uv[:,2]
            vis=np.concatenate([tar,other,hand,tar-hand,other-hand],axis=-1)
            proprio=np.c_[q,prev]
            if mode in ('proprio','width'):vis*=0
            if mode=='vision':proprio*=0
            if mode=='width':
                proprio[:,:6]=0;proprio[:,8:]=0
            features=np.c_[vis,proprio]
            x.append(np.c_[features,np.diff(features,axis=0,prepend=features[:1])])
            delta=(height[:,goal]-height[:,1-goal])/.12
            y.append(np.clip(delta,-1,1));lift.append(height[:,goal]>.04)
            meta.append([int(r[k]) for k in ('group','rep','scenario')]+[goal])
    return tuple(torch.as_tensor(np.array(v),dtype=torch.float32,device=device) for v in (x,y,lift)),np.array(meta)

class Model(nn.Module):
    def __init__(self,d,mode):
        super().__init__();self.mode=mode
        self.cell=nn.GRU(d,48,batch_first=True);self.plane=nn.Linear(48,2)
        self.scalar=nn.Linear(48,1);self.forecast=nn.Linear(48,1)
    def forward(self,x):
        h=self.cell(x)[0];p=self.plane(h)
        a=nn.functional.normalize(p[:,2:-2]-p[:,:-4],dim=-1,eps=1e-4)
        b=nn.functional.normalize(p[:,4:]-p[:,2:-2],dim=-1,eps=1e-4)
        s=a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
        if self.mode=='scalar':s=self.scalar(h[:,4:]).squeeze(-1).tanh()
        return s,self.forecast(h[:,4:]).squeeze(-1),p

def train(root,mode,train,val,device):
    (x,y,hit),_=batch(train,mode,device);(v,vy,vhit),_=batch(val,mode,device)
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.003)
    torch.manual_seed(173);model=Model(x.shape[-1],mode).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=float('inf')
    for step in range(550):
        ix=torch.randint(len(x),(48,),device=device)
        pred,logit,_=model((x[ix]-mu)/sd)
        def loss(pred,logit,y,hit):
            return (pred[:,:-4]-y[:,8:]).square().mean()+.3*nn.functional.binary_cross_entropy_with_logits(logit[:,:-4],hit[:,8:])
        l=loss(pred,logit,y[ix],hit[ix]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%25==24:
            with torch.no_grad():
                a,b,_=model((v-mu)/sd);val_loss=float(loss(a,b,vy,vhit))
            if val_loss<best:
                best=val_loss
                torch.save(dict(state=model.state_dict(),mean=mu,std=sd,val=best,step=step+1),root/(mode+'.pt'))

def auc(y,p):
    return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None

def evaluate(root,mode,test,device):
    (x,y,hit),m=batch(test,mode,device);ck=torch.load(root/(mode+'.pt'),map_location=device,weights_only=True)
    model=Model(x.shape[-1],mode).to(device);model.load_state_dict(ck['state'])
    with torch.no_grad():s,b,p=model((x-ck['mean'])/ck['std'])
    s=s.cpu().numpy();pred=b.sigmoid().cpu().numpy();p=p.cpu().numpy()
    h=np.repeat(np.stack([r['height'] for r in test]),2,axis=0)
    tar=h[np.arange(len(m)),:,m[:,3]];other=h[np.arange(len(m)),:,1-m[:,3]]
    tick=test[0]['tick'][4:-4];n=len(tick)
    future=tar[:,8:];fo=other[:,8:]
    def stats(rows):
        hi=(future[rows]>.04)&(fo[rows]<=.04)
        lo=(fo[rows]>.04)&(future[rows]<=.04)
        good=(s[rows,:n]>0)*hi+(s[rows,:n]<0)*lo
        return dict(examples=int(rows.sum()),ticks=int(hi.sum()+lo.sum()),sign_accuracy=float(good.sum()/max(1,hi.sum()+lo.sum())),
               direction_auc=auc(hi[hi|lo],s[rows,:n][hi|lo]),
               target_forecast_auc=auc(future[rows].ravel()>.04,pred[rows,:n].ravel()),
               signed_future_mae=float(np.abs(s[rows,:n]-np.clip((future[rows]-fo[rows])/.12,-1,1)).mean()))
    results={name:stats(rows) for name,rows in [('all',np.ones(len(m),bool)),('novel_combo',m[:,1]==3),('seen_combo',m[:,1]!=3)]}
    # Within a physical history, compare scores under the two possible goals at every future single-lift time.
    by_group=[]
    for g in np.unique(m[:,0]):
        i=np.flatnonzero((m[:,0]==g)&(m[:,3]==0));a=(future[i]>.04)!=(fo[i]>.04)
        order=np.sign((s[i,:n]-s[i+1,:n])*(future[i]-fo[i]))
        by_group.append(float(np.mean((.5+.5*order)[a])))
    rng=np.random.default_rng(173);bs=rng.choice(by_group,(4000,len(by_group))).mean(1)
    results['matched_goal_ranking']=dict(mean=float(np.mean(by_group)),layout_bootstrap=np.quantile(bs,[.025,.975]).tolist(),groups=by_group)
    # Labels here identify what actually happened on the approached object in each native attempt.
    aimed=(m[:,1]//2)^(m[:,1]%2);first=h[np.arange(len(m)),44,aimed]>.04
    second=h[np.arange(len(m)),-1,aimed]>.04
    results['physical_cases']={k:int(np.sum(mask)//2) for k,mask in [('both_lifts',first&second),('recovered',~first&second),('failed',~first&~second),('first_only',first&~second)]}
    np.savez_compressed(root/(mode+'_chronology.npz'),meta=m,tick=test[0]['tick'][4:],score=s,forecast=pred,plane=p,height=h,aperture=np.repeat(np.stack([np.abs(r['q'][:,6]-r['q'][:,7]) for r in test]),2,0))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--device',default='cuda');a=p.parse_args()
    root=a.root;files=sorted((root/'inputs').glob('*.npz'))
    groups=lambda f:int(f.stem[1:3])
    trainset=read([f for f in files if groups(f)<12]);val=read([f for f in files if 30<=groups(f)<34]);assert (len(trainset),len(val))==(108,48)
    for mode in MODES:train(root,mode,trainset,val,a.device)
    test=read([f for f in files if groups(f)>=38]);assert len(test)==96
    results={mode:evaluate(root,mode,test,a.device) for mode in MODES}
    (root/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
