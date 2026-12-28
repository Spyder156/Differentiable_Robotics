"""End-to-end camera learning from measured, counterfactual native robot outcomes."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from camera import Tail,load_camera,sha,write
from study import Data,SEEDS,Motor,warm,initial,task_loss,distance,norm_grad,validation,snapshot

MODES=('native_frozen','native_no_targets','native_command','native_real','native_shuffled')
def hash_split():
    return {(suite,t) for suite in ('spatial','object','goal') for t in sorted(range(10),key=lambda n:hashlib.sha256(f'camera-cluster-holdout/{suite}/{n}'.encode()).digest())[:2]}
def setup(base):
    root=base/'native_training';root.mkdir(exist_ok=True);physical=root/'physical';physical.mkdir(exist_ok=True)
    for n in ('models','evaluation'): (root/n).mkdir(exist_ok=True)
    for src,dest in [(base/'encoder_v1c_step6000.pt',root/'encoder_v1c_step6000.pt'),(base/'code',root/'code'),(base/'physical/actual_native.npz',physical/'actual_native.npz')]:
        if not dest.exists():dest.symlink_to(src)
    meta=json.loads((base/'physical/branch_source.json').read_text());keys={v:k for k,v in json.loads((base/'tasks.json').read_text()).items()};seen={};hold=hash_split()
    roster=[]
    for row in meta['roster']:
        r=dict(row);identifier=(r['suite'],r['task'])
        if r['part']!='test' and identifier not in seen:
            with np.load(r['path']) as f:name=str(f['task_name'])
            seen[identifier]=int(keys[name])
        r['original_part']=r['part']
        if r['part']!='test':r['part']='validation' if identifier in hold else 'train' if r['part']=='train' else 'same_task_validation'
        r['native_transfer_group']='excluded10' if r['suite']=='10' else 'six_withheld_source' if identifier in hold else 'source_camera_training_task'
        roster.append(r)
    assert len(seen)==30 and len(set(seen.values()))==30
    train_tasks={v for k,v in seen.items() if k not in hold};valid_tasks={v for k,v in seen.items() if k in hold}
    ds=Data(base);source=ds.ids['train'];ds.ids['train']=np.array([i for i in source if ds.plan[i]['task'] in train_tasks])
    ds.ids['validation']=np.array([i for i,r in enumerate(ds.plan) if r['part'] in ('train','validation') and r['task'] in valid_tasks])
    ds.ids['familiar']=np.array([i for i in ds.ids['familiar'] if ds.plan[i]['task'] in train_tasks])
    tr=ds.ids['train'];ds.positive=tr[(ds.ev[tr]!=0).any(1).cpu().numpy()]
    wt=float((ds.ev[tr].numel()/(ds.ev[tr]!=0).sum()).sqrt());ds.weight=torch.tensor([1.,wt,wt],device='cuda')
    z=ds.a['z'][tr,0].float().reshape(-1,2304);ds.vmu=z.mean(0);sq=(z-ds.vmu).square().mean(0)
    ds.vsd=torch.cat([sq[:256].mean().sqrt().expand(256),sq[256:].mean().sqrt().expand(2048)]).clamp_min(.001)
    ds.qmu=ds.q[tr].mean((0,1));ds.qsd=ds.q[tr].std((0,1)).clamp_min(.005);ds.amu=ds.action[tr,:,:6].mean((0,1));ds.asd=ds.action[tr,:,:6].std((0,1)).clamp_min(.05)
    count={k:sum(r['part']==k for r in roster) for k in ('train','validation','same_task_validation','test')};assert list(count.values())==[192,60,48,40]
    init=dict(source=sha(base/'physical/branch_source.json'),demo=sha(base/'data_lock.json'),protocol=sha(base/'code/NATIVE_TRAIN_PROTOCOL.md'),native_splits=count,
        exact_task_map={f'{k[0]}/{k[1]}':v for k,v in seen.items()},source_ids=sorted(train_tasks),held_source_ids=sorted(valid_tasks),
        native=[{k:r[k] for k in ('key','part','original_part','native_transfer_group','source_sha')} for r in roster],
        demo_indices={k:v.tolist() for k,v in ds.ids.items()},demo_stats={k:dict(windows=len(v),episodes=len({(ds.plan[i]['task'],ds.plan[i]['ep']) for i in v}),switches=int((ds.ev[v]!=0).sum())) for k,v in ds.ids.items()})
    dest=root/'split.json'
    if not dest.exists():write(dest,init)
    else:assert json.loads(dest.read_text())==init
    return root,ds,roster

class BranchData:
    def __init__(self,root,roster):
        self.hidden=np.load('/tmp/continuity-camera-hidden/branch.npy',mmap_mode='r')
        self.q=torch.tensor(np.load(root/'physical/actual_native.npz')['delta'],device='cuda').float()
        self.train=np.array([i for i,r in enumerate(roster) if r['part']=='train']);v=self.q[self.train];self.mu=v.mean(0)
        self.scale=v.flatten(0,2).std(0).clamp_min(1);resid=v-self.mu;self.rscale=resid.flatten(0,2).std(0).clamp_min(1)
    def batch(self,rng):
        # Shuffling stays within each motor primitive and horizon; derangement ensures distinct states.
        idx=rng.choice(self.train,4,replace=False);h=int(rng.integers(2));shuffled=rng.choice(self.train,4,replace=False)
        while np.any(idx==shuffled):shuffled=rng.choice(self.train,4,replace=False)
        return idx,h,shuffled
    def images(self,idx,h):
        pos=[0]+list(range(1+h*7,8+h*7))
        return torch.from_numpy(np.array(self.hidden[idx][:,:,pos])).cuda()
    def target(self,idx,h,mode):
        base=self.mu[h]/self.scale
        if mode=='native_command':return base[None].expand(len(idx),-1,-1)
        return base[None]+(self.q[idx,h]-self.mu[h])/self.rscale

class ForkHead(nn.Module):
    def __init__(self):
        super().__init__();self.context=nn.Sequential(nn.Linear(2304,80),nn.LayerNorm(80),nn.GELU())
        self.effect=nn.Sequential(nn.Linear(2304,128),nn.GELU(),nn.Linear(128,72))
        self.actions=nn.Embedding(7,32);self.horizon=nn.Embedding(2,8)
        self.forward_model=nn.Sequential(nn.Linear(120,96),nn.GELU(),nn.Linear(96,72))
        self.inverse=nn.Sequential(nn.Linear(152,96),nn.GELU(),nn.Linear(96,4))
    def forward(self,v,h):
        b,n=v.shape[:2];ctx=self.context(v[:,:,0])[:,:,None].expand(-1,-1,7,-1);eff=self.effect(32*(v[:,:,1:]-v[:,:,:1]))
        a=self.actions.weight[None,None].expand(b,n,-1,-1);hor=self.horizon.weight[h][None,None,None].expand(b,n,7,-1)
        proposal=self.forward_model(torch.cat([ctx,a,hor],-1))
        logits=F.normalize(proposal,dim=-1)@F.normalize(eff,dim=-1).transpose(-1,-2)/.13
        return logits,self.inverse(torch.cat([ctx,eff],-1))
def native_loss(outputs,target):
    logits,p=outputs;truth=torch.arange(7,device='cuda').expand(*logits.shape[:-2],7).reshape(-1)
    ce=.5*(F.cross_entropy(logits.reshape(-1,7),truth)+F.cross_entropy(logits.transpose(-1,-2).reshape(-1,7),truth))
    cost=F.smooth_l1_loss(p,target[:,None].expand_as(p))
    return ce+cost,ce,cost

def ids_demo(ds,rng):
    return np.r_[rng.choice(ds.ids['train'],1),rng.choice(ds.positive,1)]
def get_models(root,seed,trainable):
    torch.manual_seed(10000+seed);motor,tail=initial(root,seed,True);aux=ForkHead().cuda()
    if not trainable:
        tail.requires_grad_(False)
    return motor,tail,aux
def native_v(ds,bd,idx,h,tail):return (tail(bd.images(idx,h))-ds.vmu)/ds.vsd

def calibrate(root,ds,bd,s):
    path=root/'models'/f'calibration_{s}.json'
    if path.exists():return json.loads(path.read_text())
    motor,tail,aux=get_models(root,s,True);params=list(tail.parameters());rng=np.random.default_rng(7789+s);records=[]
    for _ in range(4):
        ii=ids_demo(ds,rng);idx,h,_=bd.batch(rng);v=ds.visual(ii,tail);demo=task_loss(ds,ii,ds.motor(ii,motor,v));d=norm_grad(torch.autograd.grad(demo,params))
        z=native_v(ds,bd,idx,h,tail);opt=distance(z[:,0]-z[:,1]).mean();o=norm_grad(torch.autograd.grad(opt,params,retain_graph=True))
        loss,ce,inv=native_loss(aux(z,h),bd.target(idx,h,'native_real'));a=norm_grad(torch.autograd.grad(loss,params))
        records.append(dict(demo=float(demo.detach()),correspondence=float(ce.detach()),inverse=float(inv.detach()),indices=idx.tolist(),grad={'demo':d,'optical':o,'native':a},horizon=h))
    rec=dict(rows=records,optical=float(np.median([q['grad']['demo']/q['grad']['optical'] for q in records])),native=float(np.median([q['grad']['demo']/q['grad']['native'] for q in records])));write(path,rec);return rec

def fit(root,ds,bd,s,mode):
    tag=f'{mode}_{s}';p=root/'models'/tag
    if p.with_suffix('.json').exists():return
    begin=time.monotonic();cal=calibrate(root,ds,bd,s);trainable=mode!='native_frozen';motor,tail,aux=get_models(root,s,trainable);rng=np.random.default_rng(9917+s)
    use=mode in ('native_command','native_shuffled','native_real')
    groups=[dict(params=motor.parameters(),lr=.00012),dict(params=aux.parameters(),lr=.0004)]
    if trainable:groups.append(dict(params=tail.parameters(),lr=.000009))
    opt=torch.optim.AdamW(groups,weight_decay=.005);curve=[];va=[];grad=[]
    for step in range(601):
        if step%200==0:
            score,thr,m=validation(ds,motor,tail if trainable else None);va.append(dict(step=step,score=score,threshold=thr,macro=m))
        if step==600:break
        ii=ids_demo(ds,rng);idx,h,other=bd.batch(rng);v=ds.visual(ii,tail if trainable else None);demo=task_loss(ds,ii,ds.motor(ii,motor,v))
        z=native_v(ds,bd,idx,h,tail);optical=distance(z[:,0]-z[:,1]).mean()
        y=bd.target(other if mode=='native_shuffled' else idx,h,'native_command' if mode=='native_command' else 'native_real')
        loss,ce,inv=native_loss(aux(z,h),y);total=demo+cal['optical']*optical+(cal['native']*loss if use else 0)
        opt.zero_grad();total.backward()
        if step in (0,199,599):
            norms={k:norm_grad([p.grad for p in module.parameters()]) for k,module in [('motor',motor.gru)]+([('transformer',tail.block),('grid',tail.grid),('cls',tail.cls),('finalnorm',tail.norm)] if trainable else [])}
            assert min(norms.values())>0
            grad.append(dict(step=step,weights=norms))
        if trainable:nn.utils.clip_grad_norm_(tail.parameters(),1)
        nn.utils.clip_grad_norm_(motor.parameters(),2);nn.utils.clip_grad_norm_(aux.parameters(),2);opt.step()
        if step%30==0:curve.append(dict(step=step,demo=float(demo.detach()),optical=float(optical.detach()),contrast=float(ce.detach()),native_inverse=float(inv.detach())))
    snapshot(root,motor,tail if trainable else None,p.with_suffix('.pt'));torch.save(aux.state_dict(),root/'models'/(tag+'_aux.pt'))
    write(p.with_suffix('.json'),dict(mode=mode,seed=s,threshold=thr,fixed_sha=sha(p.with_suffix('.pt')),aux_sha=sha(root/'models'/(tag+'_aux.pt')),gradient=grad,validation=va,training=curve,calibration=cal,seconds=round(time.monotonic()-begin,2)))
    print(tag,'seconds',round(time.monotonic()-begin,1),'val',m,flush=True)

def run(base):
    torch.set_num_threads(1);root,ds,roster=setup(base);bd=BranchData(root,roster)
    for s in SEEDS:
        warm(root,ds,s)
        for mode in MODES:fit(root,ds,bd,s,mode)
    arms={f'{m}_{s}':json.loads((root/'models'/f'{m}_{s}.json').read_text()) for s in SEEDS for m in MODES}
    write(root/'fit_lock.json',dict(code=sha(Path(__file__)),split=sha(root/'split.json'),time=time.time(),arms={k:{n:v[n] for n in ('fixed_sha','aux_sha','threshold')} for k,v in arms.items()}));print('Native camera fit lock complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
