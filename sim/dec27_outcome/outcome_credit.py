"""Train only on measured continue versus retry terminal payoff."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
import goal_query
from native_anchor import AnchorAssets
ROOT=Path(sys.argv[1]);IDENT=Path(sys.argv[2]);OUT=ROOT/'outcome_credit';OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
def gather(groups,reps,source,visual,proj):
    rows=[];ids=[];gids=[]
    for g in groups:
        for rep in reps:
            name=f'i{g:03}_s{rep:02}'
            p=(IDENT/'prefixes' if source is None else source)/(name+'.npz')
            with np.load(p) as a:q=a['proprio'][1::2];cmd=a['prev_action'][1::2];rgb=a['rgb'][1::2]
            z=visual.vision_batch(rgb)
            cm,cb,pm,pb=proj
            d=torch.cat([(z[:,:768]-cm)@cb,((z[:,768:].reshape(-1,16,768)-pm)@pb).flatten(1)],1)
            rows.append(dict(group=g,rep=rep%4,scenario=0,uv=np.zeros((len(q),3,2)),dino=d.half().cpu().numpy(),q=q,prev=cmd,height=np.zeros((len(q),2))))
            ids.extend([name+'_white',name+'_red']);gids.extend([g,g])
    x=goal_query.pack(rows,'query_geometry','cuda')[0][0]
    return x,ids,np.array(gids)
def labels(ids,source=None):
    if source is None:
        bank={}
        for split in ['train','validation']:
            for line in (IDENT/(split+'.jsonl')).read_text().splitlines():
                a=json.loads(line);bank[a['id']]=[a['continue_success'],a['replan_success']]
        return np.array([bank[k]for k in ids])
    values=[]
    for k in ids:
        name,color=k.rsplit('_',1);g=int(color=='red')
        a=json.loads((source/(name+'.json')).read_text())['success'];values.append([a[0][g],a[1+g][g]])
    return np.array(values,dtype=int)
def action_score(model,x):
    s,_,_=model(x)
    return s[:,-1]
def fit_one(x,val,y,vy,seed,mode,path):
    torch.manual_seed(seed);mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.005)
    flat=x[:,:,:-16].reshape(-1,32);mu[:-16]=flat.mean(0).repeat(16);sd[:-16]=flat.std(0).clamp_min(.005).repeat(16)
    x=(x-mu)/sd;val=(val-mu)/sd
    net=goal_query.Reader(x.shape[-1],mode).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
    def loss(s,y):
        delta=y[::2]-y[1::2];active=delta!=0
        rank=(nn.functional.softplus(-4*(s[::2]-s[1::2])*delta.sign())*active).sum()/active.sum().clamp_min(1)
        return (s-y).square().mean()+.15*rank
    best=float('inf')
    for n in range(450):
        k=torch.randint(len(x)//2,(24,),device='cuda')*2;i=torch.stack([k,k+1],1).flatten()
        l=loss(action_score(net,x[i]),y[i]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if n%15==14:
            with torch.no_grad():v=float(loss(action_score(net,val),vy))
            if v<best:
                best=v;torch.save(dict(model=net.state_dict(),mu=mu,sd=sd,step=n+1,val_loss=v),path)
def forecast(xs,path,m):
    ck=torch.load(path,weights_only=True);net=goal_query.Reader(xs.shape[-1],m).cuda();net.load_state_dict(ck['model']);net.eval()
    with torch.no_grad():return action_score(net,(xs-ck['mu'])/ck['sd']).cpu().numpy()
def main():
    assets=AnchorAssets()
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:proj=[torch.as_tensor(f[k],device='cuda')for k in ['mu0','basis0','mu1','basis1']]
    x,keys,groups=gather(range(30),range(4),None,assets,proj);v,vkeys,_=gather(range(30,38),range(4),None,assets,proj)
    y=torch.from_numpy(np.diff(labels(keys),axis=1)[:,0].copy()).float().cuda();vy=torch.from_numpy(np.diff(labels(vkeys),axis=1)[:,0].copy()).float().cuda()
    modes=['query_geometry','query_scalar'];spec=[]
    for variant in ['all4','omit3']:
        keep=np.array([variant=='all4' or '_s03_' not in k for k in keys])
        for m in modes:
            ckpts=[]
            for seed in [11,22,33]:
                p=OUT/f'{variant}_{m}_{seed}.pt';fit_one(x[keep],v,y[keep],vy,seed,m,p);ckpts.append(p)
            spec.append((variant,m,ckpts))
    (OUT/'freeze.json').write_text(json.dumps({p.name:sha256(p.read_bytes()).hexdigest()for _,_,ps in spec for p in ps},indent=2))
    dec={}
    for name,gs,reps,source in [('jitter4',range(38,46),range(4,8),ROOT/'placements/forks'),('jitter8',range(46,50),range(8,12),ROOT/'ground_placement/forks')]:
        z,ids,groups=gather(gs,reps,source,assets,proj);dec[name]=dict(ids=ids,arms={})
        for variant,m,ps in spec:
            sc=np.mean([forecast(z,p,m)for p in ps],0);cal=np.mean([forecast(v,p,m)for p in ps],0);th=float(np.median(cal))
            order=sorted(range(len(ids)),key=lambda i:(-sc[i],ids[i]));take=np.zeros(len(ids),bool);take[order[:len(ids)//2]]=True
            dec[name]['arms'][variant+'_'+m]=dict(scores=sc.tolist(),budget=take.tolist(),threshold=(sc>th).tolist(),source_threshold=th)
    (OUT/'choices.json').write_text(json.dumps(dec,indent=2));results={}
    for name,ds in dec.items():
        a=labels(ds['ids'],ROOT/('placements' if name=='jitter4' else 'ground_placement')/'forks');gain=a[:,1]-a[:,0]
        rec={}
        for m,r in ds['arms'].items():
            entry={'auc_benefit':float(roc_auc_score(gain>0,r['scores']))}
            for rule in ['budget','threshold']:
                d=np.array(r[rule],int);actual=a[np.arange(len(d)),d]
                entry[rule]=dict(success=int(actual.sum()),n=len(a),calls=int(d.sum()),outcomes=actual.tolist())
            rec[m]=entry
        results[name]=dict(arms=rec,n=len(a),continue_success=int(a[:,0].sum()),retry_success=int(a[:,1].sum()))
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
