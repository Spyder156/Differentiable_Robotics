"""Joint pixel-tail, frame-local geometry, causal ACT mixer and boundary learning."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from policy import Actor,H,K
from clock import Clock,probabilities,decisions
from train_actor import language
from pixel_camera import PixelCamera
from straight_model import curvature,guards
from train import atomic,sha


OPTIONS=(0,6,7,8,9,10,11,12,13,14)
VARIANTS=('frozen_signed','train_signed','frozen_stopped','train_stopped','frozen_direct','train_direct')


class ActorVideoBank:
    def __init__(self,root,data,store):
        self.store=store;self.rows=json.loads((root/'pixel/windows.json').read_text())['windows'];self.parts={};self.physical={};self.source_cells={}
        for i,r in enumerate(self.rows):
            self.parts.setdefault(r['split'],[]).append(i);t=r['t']
            with np.load(data/'episodes'/r['file']) as f:
                a=f['a'][t:t+28];pidx=(np.arange(t,t+28)-1).clip(0)
                p=f['a'][pidx].copy()
                if t==0:p[0]=0
                self.physical[i]=(f['q'][t:t+28],p,a)
                self.source_cells[i]=f['raw'][t:t+28]
    def batch(self,indices,offsets,lang):
        hs=[];q=[];p=[];a=[];raw=[];tasks=[]
        for i,start in zip(indices,offsets):
            # Five preceding camera observations plus the entire 20-control target.
            sl=slice(start-5,start+20);h=np.load(self.store/f'w{i:05d}.npy',mmap_mode='r')
            hs.append(h[sl]);raw.append(self.source_cells[i][sl]);qr,pr,ar=self.physical[i];q.append(qr[sl]);p.append(pr[sl]);a.append(ar[start:start+20]);tasks.append(self.rows[i]['task'])
        gpu=lambda xs:torch.from_numpy(np.stack(xs)).cuda()
        return gpu(hs),gpu(raw).float(),gpu(q),gpu(p),lang[tasks],gpu(a)


class PixelActor(nn.Module):
    def __init__(self,root,variant,initial,prior):
        super().__init__();self.variant=variant;self.adapt=variant.startswith('train')
        self.camera=PixelCamera(root/'dino',root/'data/projections.npz').cuda().load_continuation(initial)
        self.camera.backbone.requires_grad_(False);self.camera.backbone.encoder.layer[-1].requires_grad_(self.adapt);self.camera.backbone.layernorm.requires_grad_(self.adapt)
        self.actor=Actor().cuda();p=prior/'models/straight_11.pt';assert sha(p)==json.loads(p.with_suffix('.json').read_text())['weight'];self.actor.load_state_dict(torch.load(p,weights_only=True))
        kind='direct' if variant.endswith('direct') else 'signed';self.clock=Clock(kind).cuda();r=prior/'routers'/f'straight_11_{kind}.pt';rj=json.loads(r.with_suffix('.json').read_text());assert sha(r)==rj['weights'] and rj['actor_sha256']==sha(p)
        cr=torch.load(r,weights_only=True);self.clock.load_state_dict(cr['weights']);self.threshold=cr['threshold']
        self.ancestry=dict(image=sha(initial),actor=sha(p),router=sha(r))
    def pixel_params(self):
        return list(self.camera.backbone.encoder.layer[-1].parameters())+list(self.camera.backbone.layernorm.parameters())
    def image(self,h):
        b,t=h.shape[:2];x=self.camera.cells(h.flatten(0,1)).reshape(b,t,17,32);return self.camera.encoder(x).half().float()
    def forward(self,h,q,prev,text,truth,stop=None):
        z=self.image(h)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mixed=self.actor.observe(z,q,prev,text);hist=torch.stack([mixed[:,t:t+H] for t in OPTIONS],1)
            y,_,_=self.actor.plan(hist.reshape(-1,H,192))
        y=y.float().reshape(len(z),len(OPTIONS),K,7);target=(truth-self.actor.am)/self.actor.astd
        base=(y[:,0]-target).abs().mean(-1);cost=[]
        for j,t in enumerate(OPTIONS[1:],1):
            new=(y[:,j,:K-t]-target[:,t:]).abs().mean(-1)
            cost.append((base[:,:t].sum(1)+new.sum(1))/K)
        h=mixed[:,H-1:].float()
        if stop if stop is not None else self.variant.endswith('stopped'):h=h.detach()
        return torch.stack(cost,1),self.clock(h),z
    def export(self):
        return dict(variant=self.variant,actor=self.actor.state_dict(),clock=self.clock.state_dict(),encoder=self.camera.encoder.state_dict(),block=self.camera.backbone.encoder.layer[-1].state_dict(),layernorm=self.camera.backbone.layernorm.state_dict(),ancestry=self.ancestry)
    def load_export(self,obj):
        self.actor.load_state_dict(obj['actor']);self.clock.load_state_dict(obj['clock']);self.camera.encoder.load_state_dict(obj['encoder']);self.camera.backbone.encoder.layer[-1].load_state_dict(obj['block']);self.camera.backbone.layernorm.load_state_dict(obj['layernorm'])


def objective(cost,score,z,raw,prior_z,threshold):
    p=probabilities(score-threshold);c=cost.detach();reg=(c-c.mean(1,keepdim=True))/c.std(1,keepdim=True).clamp_min(.012)
    routing=(p*reg).sum(1).mean();motor=(p.detach()*cost).sum(1).mean()
    retain=F.smooth_l1_loss(z,prior_z)+.2*guards(z,raw)+.05*curvature(z[:,:,0])
    return motor+.085*routing+.12*retain,routing


def audit(system,packet,prior_z):
    h,raw,q,prev,lang,truth=packet;system.train()
    def arm(stop):
        c,s,z=system(h,q,prev,lang,truth,stop);_,r=objective(c,s,z,raw,prior_z,system.threshold)
        groups=dict(camera=[p for p in system.pixel_params() if p.requires_grad],frame=list(system.camera.encoder.parameters()),mixed=list(system.actor.sensor.parameters()),clock=list(system.clock.parameters()))
        out={};flat=[p for group in groups.values() for p in group];grads=torch.autograd.grad(r,flat,allow_unused=True);i=0
        for k,g in groups.items():
            vec=[v.float().square().sum() for v in grads[i:i+len(g)] if v is not None];out[k]=float(torch.stack(vec).sum().sqrt()) if vec else 0.;i+=len(g)
        return c.detach(),s.detach(),out
    c,s,through=arm(False);d,t,block=arm(True);drift=max(float((c-d).abs().max()),float((s-t).abs().max()))
    assert drift==0 and (not system.adapt or through['camera']>0) and through['frame']>0 and through['mixed']>0 and block['camera']==0 and block['frame']==0 and block['mixed']==0 and block['clock']>0
    return dict(through=through,stopped=block,forward_drift=drift)


@torch.inference_mode()
def measure(system,bank,prior,lang,part,threshold,tune):
    system.eval();indices=bank.parts[part];cc=[];ss=[];codes=[];ret=[];records=[]
    for lo in range(0,len(indices),4):
        ids=indices[lo:lo+4];h,raw,q,prev,text,y=bank.batch(ids,[6]*len(ids),lang);c,s,z=system(h,q,prev,text,y)
        ref=prior[h.new_tensor(ids,dtype=torch.long),1:26].float()
        cc.append(c);ss.append(s);codes.append(z[:,5,0]);ret.append(F.cosine_similarity(z.flatten(2),ref.flatten(2),dim=-1).mean(1))
    c=torch.cat(cc);s=torch.cat(ss);z=torch.cat(codes);ret=torch.cat(ret);ix=torch.arange(len(c),device='cuda')
    if tune:_,threshold=min((float(c[ix,decisions(s,t)].mean()),float(t)) for t in np.arange(-5,5.01,.25))
    picked=decisions(s,threshold);choices=c[ix,picked];fixed=c[:,4];e=torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0);rank=float(e.sum().square()/e.square().sum())
    for j,i in enumerate(indices):records.append(dict(task=bank.rows[i]['task'],id=bank.rows[i]['id'],phase=int(6+picked[j]),chosen=float(choices[j]),fixed=float(fixed[j]),retention=float(ret[j])))
    system.train();return dict(count=len(c),threshold=threshold,chosen=float(choices.mean()),fixed=float(fixed.mean()),rank=rank,retention=float(ret.mean()),rows=records)


def initial_cache(root,base,store,bank,initial):
    out=root/'pixel_actor';path=out/'initial_features.npy'
    if path.exists():return np.load(path,mmap_mode='r')
    cam=PixelCamera(root/'dino',base/'projections.npz').cuda().load_continuation(initial)
    tmp=out/'initial_features.part.npy';arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(len(bank.rows),28,17,32))
    with torch.inference_mode():
        for i in range(len(bank.rows)):
            h=torch.from_numpy(np.load(store/f'w{i:05d}.npy')).cuda();arr[i]=cam.encoder(cam.cells(h)).half().cpu().numpy()
    arr.flush();del arr;tmp.replace(path);return np.load(path,mmap_mode='r')


def run(root,data,store,steps):
    out=root/'pixel_actor';models=out/'models';models.mkdir(parents=True,exist_ok=True);prior=out/'prior';initial=root/'pixel/models/lastblock_straight_11.pt'
    spec=dict(initial='True final-DINO-block straightened seed 11, all motor arms use identical initial camera. Verified source ACT straight seed 11 and source-trained causal geometric or scalar routers.',camera_scope='Full last ViT block and output normalization can adapt. The exterior-frame regional encoder, ACT instruction/proprio mixer, motor and clock train in every fitted condition.',groups=list(VARIANTS),steps=steps,batch=4,command_budget='Exactly two calls/20 ticks. Second hard decision first threshold crossing from phase 6 through 13; mandatory at 14. Nine true action losses for all eligible plans receive survival-weighted boundary credit during training.',windows=sha(root/'pixel/windows.json'),native='Tasks 0 and 7 × four suites × independently registered starts 17 and 40 = 16 states per configuration; same weights under causal gate and fixed10.',code=sha(Path(__file__)),validation='One complete 20-tick block starting at local index 6 per window, full 5-frame preceding context. All held-out instructions evaluated once, after per-arm source-validation threshold calibration. One motor seed; representational study is three seeds.')
    lock=out/'protocol.json'
    if lock.exists():assert json.loads(lock.read_text())==spec
    else:atomic(lock,spec)
    # The earlier preregistered camera study has priority on this worker.
    while len(list((root/'pixel/models').glob('*.json')))<12:time.sleep(20)
    bank=ActorVideoBank(root,data,store);lang=language(prior);cache=torch.from_numpy(np.asarray(initial_cache(root,data,store,bank,initial)).copy()).cuda()
    for variant in ('initial',)+VARIANTS:
        ck=models/(variant+'.pt');r=models/(variant+'.json')
        if r.exists():assert sha(ck)==json.loads(r.read_text())['sha256'];continue
        torch.manual_seed(11);rng=np.random.default_rng(70991);m=PixelActor(root,variant,initial,prior);t0=time.monotonic();trace=[]
        first=bank.parts['validation'][:2];packet=bank.batch(first,[6]*len(first),lang);ref=cache[first,1:26].float()
        before=audit(m,packet,ref);g=[dict(params=m.actor.parameters(),lr=.000018),dict(params=m.clock.parameters(),lr=.0003),dict(params=m.camera.encoder.parameters(),lr=.00006)]
        if m.adapt:g.append(dict(params=m.pixel_params(),lr=.000003))
        opt=torch.optim.AdamW(g,weight_decay=.0002);seen=set()
        if variant!='initial':
            for it in range(1,steps+1):
                ids=rng.choice(bank.parts['train'],4,replace=False);offset=rng.integers(5,9,4);h,raw,q,p,txt,y=bank.batch(ids,offset,lang)
                vz=torch.stack([cache[i,u-5:u+20] for i,u in zip(ids,offset)]).float();seen.update(bank.rows[i]['id'] for i in ids)
                c,s,z=m(h,q,p,txt,y);loss,_=objective(c,s,z,raw,vz,m.threshold)
                if not torch.isfinite(loss):raise ValueError((variant,it))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if it in (1,100,500,steps):
                    torch.cuda.synchronize();trace.append(dict(update=it,elapsed=time.monotonic()-t0,loss=float(loss.detach()),source_demos=len(seen)))
                    print(variant,trace[-1],flush=True)
        val=measure(m,bank,cache,lang,'validation',float(m.threshold),True);after=audit(m,packet,ref)
        tmp=ck.with_suffix('.part');obj=m.export();obj.update(threshold=val['threshold']);torch.save(obj,tmp);tmp.replace(ck)
        atomic(r,dict(sha256=sha(ck),variant=variant,source=sha(lock),initial=m.ancestry,steps=steps if variant!='initial' else 0,seen_source_demos=len(seen),timing=trace,validation=val,gradient_before=before,gradient_after=after,seconds=time.monotonic()-t0))
        del m,opt,g,obj;torch.cuda.empty_cache()
    weights={p.stem:sha(p) for p in models.glob('*.pt')};assert len(weights)==7;atomic(out/'freeze.json',weights)
    for variant in weights:
        m=PixelActor(root,variant,initial,prior);ck=torch.load(models/(variant+'.pt'),weights_only=True,map_location='cuda');m.load_export(ck)
        score=measure(m,bank,cache,lang,'unseen',ck['threshold'],False);atomic(out/(variant+'_test.json'),score);print(variant,'test',score['chosen'],score['fixed'],score['rank'],score['retention'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('store',type=Path);p.add_argument('--steps',type=int,default=1000);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.base,a.store,a.steps)

