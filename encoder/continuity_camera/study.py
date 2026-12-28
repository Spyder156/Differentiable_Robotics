"""Matched source-only downstream training with gradient-calibrated temporal or optical penalties."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from camera import Tail,load_camera,sha,write

SEEDS=(11,22,33)
PRIMARY=('frozen','clean','augment','uniform','selective')
STRONG=('uniform3','selective3')
THRESH=(.03,.05,.075,.1,.15,.2,.3,.4,.5,.6,.7,.8,.9)
torch.backends.cudnn.allow_tf32=False

class Data:
    def __init__(self,r):
        info=json.loads((r/'data_lock.json').read_text());self.plan=info['plan'];self.mmaps=[];self.addr=[];buf={k:[] for k in ('z','actions','q','prev')}
        for t in range(40):
            self.mmaps.append(np.load(Path('/tmp/continuity-camera-hidden')/f'task_{t}.npy',mmap_mode='r'))
            with np.load(r/'cache'/f'task_{t}.npz') as f:
                self.addr+= [(t,j) for j in range(len(f['index']))]
                for k in buf:buf[k].append(f[k])
        self.a={k:torch.tensor(np.concatenate(v),device='cuda') for k,v in buf.items()}
        self.ids={p:np.array([i for i,v in enumerate(self.plan) if v['part']==p]) for p in ('train','validation','familiar','withheld')};tr=self.ids['train']
        self.q=self.a['q'].float();self.action=self.a['actions'].float();self.sg=self.action[:,:,-1]>=0;old=self.a['prev'][:,4:,-1]>=0
        self.ev=torch.where(self.sg!=old,torch.where(self.sg,1,2),0).long();self.positive=tr[(self.ev[tr]!=0).any(1).cpu().numpy()]
        self.weight=torch.tensor([1.,float((self.ev[tr].numel()/(self.ev[tr]!=0).sum()).sqrt())]*1,device='cuda')[[0,1,1]]
        with np.load(r/'text_clip.npz') as f:txt=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        words=torch.tensor(txt,device='cuda').float();self.text=words[[v['task'] for v in self.plan]]
        z=self.a['z'][tr,0].float().reshape(-1,2304);self.vmu=z.mean(0);sq=(z-self.vmu).square().mean(0)
        self.vsd=torch.cat([sq[:256].mean().sqrt().expand(256),sq[256:].mean().sqrt().expand(2048)]).clamp_min(.001)
        self.qmu=self.q[tr].mean((0,1));self.qsd=self.q[tr].std((0,1)).clamp_min(.005)
        self.amu=self.action[tr,:,:6].mean((0,1));self.asd=self.action[tr,:,:6].std((0,1)).clamp_min(.05)
    def sample(self,rng):
        return np.r_[rng.choice(self.ids['train'],2),rng.choice(self.positive,2)]
    def hidden(self,ids):
        return torch.from_numpy(np.stack([self.mmaps[t][j] for t,j in (self.addr[i] for i in ids)])).cuda()
    def visual(self,ids,tail,clean=False):
        if tail is None:z=self.a['z'][ids].float()
        else:
            h=self.hidden(ids)
            if clean:h=h[:,[0,0]]
            z=tail(h)
        return (z-self.vmu)/self.vsd
    def motor(self,ids,net,v):return net(v,(self.q[ids]-self.qmu)/self.qsd,self.text[ids])

class Motor(nn.Module):
    def __init__(self):
        super().__init__();self.visual=nn.Sequential(nn.Linear(2304,160),nn.LayerNorm(160),nn.GELU(),nn.Linear(160,96))
        self.text=nn.Sequential(nn.Linear(512,48),nn.LayerNorm(48),nn.GELU());self.gru=nn.GRU(152,128,batch_first=True);self.arm=nn.Linear(128,6);self.grip=nn.Linear(128,1);self.event=nn.Linear(128,3)
    def forward(self,v,q,l):
        b,s,n,d=v.shape;z=self.visual(v);x=torch.cat([z,q[:,None].expand(-1,s,-1,-1),self.text(l)[:,None,None].expand(-1,s,n,-1)],-1)
        h=self.gru(x.reshape(b*s,n,-1))[0].reshape(b,s,n,-1)
        return self.arm(h),self.grip(h).squeeze(-1),self.event(h)

def distance(v):return .5*(v[...,:256].square().mean(-1)+v[...,256:].square().mean(-1))
def penalties(v):return {'uniform':distance(v[:,:,1:]-v[:,:,:-1]).mean(),'selective':distance(v[:,0]-v[:,1]).mean()}
def task_loss(ds,ids,ys):
    arm,grip,evt=ys;views=arm.shape[1];target=(ds.action[ids,:,:6]-ds.amu)/ds.asd
    return F.smooth_l1_loss(arm[:,:,4:],target[:,None].expand(-1,views,-1,-1))+.5*F.binary_cross_entropy_with_logits(grip[:,:,4:],ds.sg[ids,None].float().expand(-1,views,-1))+.8*F.cross_entropy(evt[:,:,4:].reshape(-1,3),ds.ev[ids,None].expand(-1,views,-1).reshape(-1),weight=ds.weight)

def emit(prob,thr):
    score=prob[:,1:].max(1);d=1+prob[:,1:].argmax(1);last=-10;out=[]
    for t in np.flatnonzero(score>=thr):
        if t-last>=4:
            last=t
            if t>=4:out.append((int(t-4),int(d[t])))
    return out
def matches(pred,obs):
    true={int(t):int(obs[t]) for t in np.flatnonzero(obs)};sign=[]
    for t,d in pred:
        ix=[i for i in range(t-2,t+3) if true.get(i)==d]
        if ix:
            i=min(ix,key=lambda j:(abs(t-j),j));sign.append(t-i);del true[i]
    return len(sign),sum(sign),sum(map(abs,sign))
def metrics(records,thr,view):
    groups={};per=[]
    for r in records:
        g=r['event'];pred=emit(r['probs'][view],thr);tp,sg,ab=matches(pred,g);e=int(np.sum(g>0))
        x=dict(index=r['index'],task=r['task'],episode=r['ep'],start=r['start'],tp=tp,alerts=len(pred),events=e,bias=sg,abs_timing=ab,mae=float(r['errors'][view]),grip_accuracy=float(r['grip'][view]),detections=pred,actual=[[int(i),int(g[i])] for i in np.flatnonzero(g)])
        groups.setdefault(r['task'],[]).append(x);per.append(x)
    alltask={}
    for t,rows in groups.items():
        p,n,e=[sum(r[k] for r in rows) for k in ('tp','alerts','events')]
        alltask[str(t)]=dict(F1=2*p/max(1,n+e) if e else None,mae=float(np.mean([r['mae'] for r in rows])),grip_accuracy=float(np.mean([r['grip_accuracy'] for r in rows])),tp=p,alerts=n,events=e)
    mean={k:float(np.mean([s[k] for s in alltask.values() if s[k] is not None])) for k in ('F1','mae','grip_accuracy')}
    return dict(macro=mean,task=alltask,window=per)

@torch.inference_mode()
def validation(ds,net,tail):
    out=[]
    for chunk in np.array_split(ds.ids['validation'],int(np.ceil(len(ds.ids['validation'])/4))):
        v=ds.visual(chunk,tail);arm,grip,evt=ds.motor(chunk,net,v);y=(ds.action[chunk,:,:6]-ds.amu)/ds.asd
        errs=(arm[:,:,4:]-y[:,None]).abs().mean((2,3)).cpu().numpy();g=((grip[:,:,4:]>=0)==ds.sg[chunk,None]).float().mean(2).cpu().numpy();pr=evt.softmax(-1).cpu().numpy()
        for j,i in enumerate(chunk):out.append(dict(**ds.plan[i],index=int(i),errors=errs[j],grip=g[j],probs=pr[j],event=ds.ev[i].cpu().numpy()))
    best=None
    for th in THRESH:
        m=metrics(out,th,0)['macro'];score=m['mae']+1-m['F1']
        if best is None or score<best[0]:best=(score,th,m)
    return best

def warm(r,ds,seed):
    p=r/'models'/f'warm_{seed}.pt'
    if p.exists():return
    torch.manual_seed(seed);rng=np.random.default_rng(seed-7);net=Motor().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005)
    for t in range(600):
        ids=ds.sample(rng);v=ds.visual(ids,None)[:,[0,0]];l=task_loss(ds,ids,ds.motor(ids,net,v));opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    torch.save(net.state_dict(),p)

def initial(r,seed,trainable):
    net=Motor().cuda();net.load_state_dict(torch.load(r/'models'/f'warm_{seed}.pt',weights_only=True,map_location='cuda'))
    return net,Tail(load_camera(r)) if trainable else None
def norm_grad(g):return torch.stack([x.detach().float().square().sum() for x in g if x is not None]).sum().sqrt().item()
def calibrate(r,ds,seed):
    p=r/'models'/f'gradient_{seed}.json'
    if p.exists():return json.loads(p.read_text())
    net,tail=initial(r,seed,True);pars=list(tail.parameters());rng=np.random.default_rng(9000+seed);rows=[]
    for i in range(4):
        ids=ds.sample(rng);v=ds.visual(ids,tail);sup=task_loss(ds,ids,ds.motor(ids,net,v));pen=penalties(v)
        grads={k:torch.autograd.grad(l,pars,retain_graph=True) for k,l in dict(action=sup,**pen).items()}
        norms={k:norm_grad(g) for k,g in grads.items()};rows.append(dict(indices=ids.tolist(),norm=norms,penalty={k:float(z.detach()) for k,z in pen.items()},
            cosine={k:float(sum((a*b).sum() for a,b in zip(grads['action'],grads[k]))/(norms['action']*norms[k])) for k in pen}))
    weights={k:float(np.median([q['norm']['action']/q['norm'][k] for q in rows])) for k in ('uniform','selective')}
    row=dict(weights=weights,source_batches=rows);write(p,row);return row

def snapshot(r,net,tail,path):
    tmp=path.with_suffix('.tmp');torch.save(dict(motor=net.state_dict(),camera=tail.state_dict() if tail else None),tmp);tmp.replace(path)
def train_one(r,ds,seed,mode,nstep):
    tag=f'{mode}_{seed}';p=r/'models'/tag
    if p.with_suffix('.json').is_file():return
    start=time.monotonic();cal=calibrate(r,ds,seed);net,tail=initial(r,seed,mode!='frozen');rng=np.random.default_rng(seed);groups=[dict(params=net.parameters(),lr=.00012)]
    if tail:groups.append(dict(params=tail.parameters(),lr=.000009))
    opt=torch.optim.AdamW(groups,weight_decay=.005);kind=mode.rstrip('3');coef=cal['weights'].get(kind,0)*(3 if mode.endswith('3') else 1)
    va=[];best=1e9;grad=[];trend=[]
    for step in range(nstep+1):
        if step%150==0:
            net.eval();score,th,m=validation(ds,net,tail);va.append(dict(step=step,score=score,threshold=th,macro=m));net.train()
            if score<best:best=score;selected=step;best_th=th;snapshot(r,net,tail,p.with_suffix('.best.pt'))
        if step==nstep:break
        idx=ds.sample(rng);v=ds.visual(idx,tail,mode=='clean');ys=ds.motor(idx,net,v);sup=task_loss(ds,idx,ys);pp=penalties(v);loss=sup+(coef*pp[kind] if coef else 0)
        opt.zero_grad();loss.backward()
        if step in (0,149,449):
            g={k:norm_grad([v.grad for v in m.parameters()]) for k,m in [('motor',net.gru)]+([('transformer',tail.block),('cls',tail.cls),('grid',tail.grid),('norm',tail.norm)] if tail else [])}
            if tail:assert min(g.values())>0 and np.isfinite(list(g.values())).all()
            grad.append(dict(step=step,grad=g))
        nn.utils.clip_grad_norm_(net.parameters(),2)
        if tail:nn.utils.clip_grad_norm_(tail.parameters(),1)
        opt.step()
        if step%25==0:trend.append([step,float(sup.detach()),float(pp['uniform'].detach()),float(pp['selective'].detach())])
    snapshot(r,net,tail,p.with_suffix('.pt'))
    write(p.with_suffix('.json'),dict(mode=mode,seed=seed,calibration=coef,chosen=selected,threshold=th,best_threshold=best_th,validation=va,gradients=grad,training=trend,seconds=round(time.monotonic()-start,2),selected_sha=sha(p.with_suffix('.best.pt')),fixed_sha=sha(p.with_suffix('.pt'))))
    print(tag,round(time.monotonic()-start,1),'selected',selected,'fixed',m,flush=True)

def train(root,secondary):
    while not (root/'data_lock.json').exists():time.sleep(4)
    ds=Data(root);start=time.monotonic();modes=STRONG if secondary else PRIMARY
    for seed in SEEDS:
        warm(root,ds,seed)
        for mode in modes:train_one(root,ds,seed,mode,450)
    tag='stress' if secondary else 'primary'
    arms={f'{m}_{s}':json.loads((root/'models'/f'{m}_{s}.json').read_text()) for s in SEEDS for m in modes}
    write(root/(tag+'_fit_lock.json'),dict(arms={k:{n:v[n] for n in ('fixed_sha','selected_sha','chosen','threshold','best_threshold','calibration')} for k,v in arms.items()},data=sha(root/'data_lock.json'),program=sha(Path(__file__)),time=time.time(),trainable_visual='block 12, final LayerNorm, CLS projection MLP and 16-grid-cell projection'))
    print(tag,'fit lock',round(time.monotonic()-start),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--stress',action='store_true');a=p.parse_args();torch.set_num_threads(1);train(a.root,a.stress)
