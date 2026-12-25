"""Use real source-camera motions to predict changes since the latest expensive visual measurement."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from student import DATA,ROOT,SEEDS,digest
from bridge import Innovation,STRIDE
from train_student import data_for,split,save,now
from native_anchor import AnchorAssets

DEST=ROOT/'innovation'
MODES=('pixels','no_current_pixels')
STEPS=850


@torch.inference_mode()
def projected_row(assets,row):
    path=DEST/'measured'/row['file']
    if path.exists():
        with np.load(path) as f:return torch.as_tensor(f['u'].astype('float32'),device='cuda')
    with np.load(DATA/'frozen_feats'/row['file']) as f:
        cls=f['cls'];grid=f['grid'].reshape(len(cls),-1)
        x=torch.as_tensor(np.concatenate((cls,grid),1).astype('float32'),device='cuda')
    u=assets.surface.inp[0]((x-assets.xmean)/assets.xstd);tmp=path.with_suffix('.part')
    with tmp.open('wb') as stream:np.savez(stream,u=u.half().cpu().numpy())
    tmp.replace(path)
    return u.half().float()


def dataset(assets,phase):
    rows=data_for(split()[phase]);(DEST/'measured').mkdir(exist_ok=True)
    for e in rows:e['u']=projected_row(assets,e)
    return rows


def samples(rows,idx,starts):
    ret={k:[] for k in ('cur','key','previous','u','prior','age','truth','action')}
    for i,b in zip(idx,starts):
        e=rows[int(i)];t=b+np.arange(STRIDE);k=t//STRIDE*STRIDE
        ret['cur'].append(e['rgb'][t]);ret['key'].append(e['rgb'][k]);ret['previous'].append(e['rgb'][np.maximum(t-1,0)])
        ret['u'].append(e['u'][k]);ret['prior'].append(e['u'][np.maximum(k-STRIDE,0)]);ret['age'].append(t-k)
        ret['truth'].append(e['u'][t]);ret['action'].append(e['a'][t])
    return {k:torch.stack(seq) if isinstance(seq[0],torch.Tensor) else torch.as_tensor(np.stack(seq),device='cuda') for k,seq in ret.items()}


def run_batch(net,b,am,sd):
    y,a=net(b['cur'],b['key'],b['previous'],b['u'],b['prior'],b['age'])
    mask=b['age']>0;target=b['truth'];err=(y-target)/net.variation
    absolute=F.smooth_l1_loss(err[mask],torch.zeros_like(err[mask]))
    dy=(y[:,1:]-y[:,:-1])/net.variation;dtrue=(target[:,1:]-target[:,:-1])/net.variation
    velocity=F.smooth_l1_loss(2*dy,2*dtrue)
    motor=F.smooth_l1_loss(a[mask],((b['action']-am)/sd)[mask].clamp(-7,7))
    return absolute+.25*velocity+.08*motor,[absolute,velocity,motor]


@torch.inference_mode()
def sequence(net,e,mode):
    n=len(e['rgb']);all_t=np.arange(n);key=(all_t//STRIDE)*STRIDE
    z=e['u'][key];old=e['u'][np.maximum(key-STRIDE,0)];age=torch.as_tensor(all_t-key,device='cuda')
    if mode=='hold':return z
    if mode=='velocity':return z+(age.float()/STRIDE)[:,None]*(z-old)
    out=[]
    for st in range(0,n,96):
        t=all_t[st:st+96];k=key[st:st+96]
        pack=lambda rr:torch.as_tensor(e['rgb'][rr],device='cuda')
        y,_=net(pack(t),pack(k),pack(np.maximum(t-1,0)),z[t],old[t],age[t]);out.append(y)
    return torch.cat(out)


def train():
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True)
    plan=dict(utc=now(),manifest=digest(DATA/'multichunk/cache/manifest.json'),source_lock=digest(ROOT/'freeze.json'),stride=STRIDE,
              hypothesis='Teaching a small camera only the visual innovation between expensive semantic measurements preserves task geometry better than reconstructing the entire language-conditioned trajectory.',
              variants=['hold','causal constant velocity','learned innovations','matched innovations with current and previous RGB replaced by last measurement RGB'],seeds=SEEDS,
              observation='True DINO image every 8 commands. All variants update original causal language/positional Transformer at every tick using exact cached attention; image correction has no proprioception, task ID, wrist or action input.',
              train='1,183 demonstrations across 30 source tasks; standardized change since the most recent measured semantic feature, derivative matching and privileged motor loss; fixed 850 updates, select 425/850 on 131 source validation demos.',
              qualification='Official 54 source validation windows. ≥80% exact teacher choices and motor costs no more than .003 above teacher for each gate; ≥2x speed versus dense on matched source episodes. Seed11 predeclared, same eligibility for hold/velocity/learned. Report all. Native scheduling requires available existing resources.',
              holdout='379 demonstrations, 10 previously studied target tasks and 40 official real pi0.5 cut cost windows. New arms exploratory. Score only after selection and speed measurements freeze.',
              files={p.name:digest(p) for p in [ROOT/'code/bridge.py',ROOT/'code/train_bridge.py']})
    if (DEST/'plan.json').exists():plan['utc']=json.loads((DEST/'plan.json').read_text())['utc']
    save(DEST/'plan.json',plan);assets=AnchorAssets(load_vision=False);train=dataset(assets,'train');val=dataset(assets,'validation')
    mu=torch.cat([e['u'][::8] for e in train]);delta=torch.cat([e['u'][8::8]-e['u'][:-8:8] for e in train])
    mean,sd=mu.mean(0),mu.std(0).clamp_min(.02);scale=delta.std(0).clamp_min(.02)
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:am=torch.as_tensor(f['a_mean'],device='cuda');astd=torch.as_tensor(f['a_std'],device='cuda')
    result={}
    for seed in SEEDS:
        for mode in MODES:
            name=f'{mode}_s{seed}';target=DEST/'models'/f'{name}.pt';receipt=target.with_suffix('.json')
            if receipt.exists() and json.loads(receipt.read_text())['sha256']==digest(target):result[target.name]=digest(target);continue
            torch.manual_seed(seed);rng=np.random.default_rng(78239+seed);net=Innovation(mode).cuda()
            net.mu.copy_(mean);net.std.copy_(sd);net.variation.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.004)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00008);hist=[];best=None
            for step in range(1,STEPS+1):
                ids=rng.integers(len(train),size=20);starts=[STRIDE*int(rng.integers(len(train[i]['z'])//STRIDE)) for i in ids]
                loss,terms=run_batch(net,samples(train,ids,starts),am,astd);opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
                if step%200==0:print(name,step,[round(float(v.detach()),3) for v in terms],flush=True)
                if step in (425,850):
                    net.eval();scores=[]
                    for e in val:
                        y=sequence(net,e,mode);g=e['u'];m=torch.arange(len(y),device='cuda')%STRIDE>0
                        scores.append(float(((y[m]-g[m])/scale).abs().mean()))
                    score=np.mean(scores);hist.append([step,score]);net.train()
                    if best is None or score<best:
                        best=score;tmp=target.with_suffix('.part')
                        torch.save(dict(mode=mode,seed=seed,step=step,model={k:v.detach().cpu() for k,v in net.state_dict().items()}),tmp);tmp.replace(target)
            save(receipt,dict(validation=hist,sha256=digest(target)));result[target.name]=digest(target)
    save(DEST/'freeze.json',dict(utc=now(),weights=result,plan=digest(DEST/'plan.json')))


if __name__=='__main__':train()

