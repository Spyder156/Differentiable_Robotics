"""Fit four matched ACT continuations per seed without native test access."""
from collections import defaultdict
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from metric import ROOT,BASE,DATA,ARMS,Model,loss,sha,atomic,words,H,K
from straight_model import VisualEncoder

class Bank:
    def __init__(self,rows,enc):
        self.rows=rows;fields=defaultdict(list);self.starts=[];self.length=[];self.lang=[];off=0
        for row in rows:
            with np.load(DATA/'episodes'/row['file']) as d:
                n=len(d['q'])
                if n<K:raise ValueError('Insufficient expert history')
                for k in ('raw','inertia','q','a'):fields[k].append(d[k])
            self.starts.append(off);self.length.append(n);self.lang.append(row['task']);off+=n
        self.d={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in fields.items()};del fields
        with torch.no_grad():
            vision=self.d.pop('raw')
            for i in range(0,len(vision),256):vision[i:i+256].copy_(enc(vision[i:i+256].float()).half())
            self.d['v']=vision
        self.starts=np.array(self.starts);self.length=np.array(self.length);self.lang=np.array(self.lang)
    def sample(self,ids,offsets,text):
        low=torch.as_tensor(self.starts[ids],device='cuda');t=low+torch.as_tensor(offsets,device='cuda')
        history=torch.maximum(t[:,None]+torch.arange(1-H,K,device='cuda'),low[:,None]);target=t[:,None]+torch.arange(K,device='cuda')
        prev=self.d['a'][(history-1).clamp_min(0)]*(history>low[:,None])[:,:,None]
        return self.d['v'][history].float(),self.d['inertia'][history].float(),self.d['q'][history],prev,text[self.lang[ids]],self.d['a'][target]
@torch.no_grad()
def evaluate(net,bank,text,arm):
    net.eval();rng=np.random.default_rng(11301);off=(rng.random(len(bank.rows))*(bank.length-K+1)).astype(int);keys=np.arange(len(off));values=[];masses=[]
    for ids in np.array_split(keys,(len(keys)+15)//16):
        cost,lp,_=net(bank.sample(ids,off[ids],text));p=lp.exp();values.append(torch.stack([cost[:,4],(cost*p).sum(1),cost.min(1).values,-.025*torch.logsumexp(lp-cost/.025,dim=1)],1).cpu().numpy());masses.append(p.cpu().numpy())
    v=np.concatenate(values).mean(0);g=np.concatenate(masses)
    return dict(episodes=len(off),fixed=float(v[0]),weighted=float(v[1]),hindsight=float(v[2]),marginal=float(v[3]),
        phase_mass=g.mean(0).tolist(),mean_phase=float((g*np.arange(6,15)).sum(1).mean()),probability_integrity=float(abs(g.sum(1)-1).max()))
def grad_norm(xs):
    xs=[v.float().square().sum() for v in xs if v is not None];return float(torch.stack(xs).sum().sqrt()) if xs else 0.
def run():
    torch.set_float32_matmul_precision('high');torch.set_num_threads(1);reg=json.loads((ROOT/'protocol.json').read_text())
    for n,h in reg['inputs'].items():
        if sha(BASE/n)!=h:raise ValueError('Parent changed: '+n)
    if sha(DATA/'design.json')!=reg['inputs']['data/design.json'] or sha(DATA/'projections.npz')!=reg['inputs']['data/projections.npz']:raise ValueError('Chronology or PCA changed')
    spec=json.loads((DATA/'design.json').read_text())['splits'];text=words(BASE/'data/text_clip.npz')
    e=VisualEncoder(False).cuda().eval();e.load_state_dict(torch.load(BASE/'encoders/predictive.pt',weights_only=True)['encoder'])
    train,val,unseen=[Bank(spec[k],e) for k in ('train','validation','unseen')];del e
    (ROOT/'diagnostics').mkdir(exist_ok=True);print('Loaded source episode counts',list(map(lambda b:len(b.rows),(train,val,unseen))),flush=True)
    for seed in (11,22):
        for arm in ARMS:
            path=ROOT/'models'/f'{arm}_{seed}.pt';receipt=path.with_suffix('.json')
            if receipt.exists():continue
            torch.manual_seed(seed);net=Model(seed,arm).cuda()
            if arm=='fixed':atomic(ROOT/'diagnostics'/f'prior_{seed}.json',dict(validation=evaluate(net,val,text,arm),unseen=evaluate(net,unseen,text,arm)))
            opt=torch.optim.AdamW([dict(params=net.actor.parameters(),lr=.000018),dict(params=net.timing.parameters(),lr=.0003)],weight_decay=.0002)
            rng=np.random.default_rng(seed+918);batch_sha=hashlib.sha256();scores={};audit={};best=float('inf');start=time.monotonic()
            for step in range(1,3001):
                ids=rng.integers(len(train.rows),size=24);of=(rng.random(24)*(train.length[ids]-K+1)).astype(int);batch_sha.update(np.stack([ids,of]).astype('<i8').tobytes())
                opt.zero_grad(set_to_none=True);net.train()
                for ix,offs in zip(np.array_split(ids,2),np.array_split(of,2)):
                    cost,lp,trajectory=net(train.sample(ix,offs,text));obj=loss(cost,lp,arm)
                    if step in (1,1000,3000) and step not in audit:
                        params=[net.timing.deform[-1].weight,*net.actor.sensor.parameters()]
                        if arm=='fixed':deform=sens=0.
                        else:
                            dr=torch.autograd.grad(loss(cost.detach(),lp,arm),params,retain_graph=True,allow_unused=True);deform=grad_norm(dr[:1]);sens=grad_norm(dr[1:])
                        audit[step]=dict(route_to_deformation=deform,route_to_motor_observation=sens,full_loss=float(obj.detach()),phase_mass=lp.detach().exp().mean(0).tolist())
                    if not torch.isfinite(obj):raise ValueError('Nonfinite objective')
                    (obj*.5).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                if step%500==0:print(seed,arm,step,float(obj.detach()),flush=True)
                if step%1000==0:
                    score=evaluate(net,val,text,arm);scores[step]=score
                    if score['fixed']<best:
                        best=score['fixed'];win=step;tmp=path.with_suffix('.part');torch.save({'actor':net.actor.state_dict(),'timing':net.timing.state_dict()},tmp);tmp.replace(path)
            ck=torch.load(path,weights_only=True);net.actor.load_state_dict(ck['actor']);net.timing.load_state_dict(ck['timing'])
            h=sha(path);external=evaluate(net,unseen,text,arm)
            atomic(receipt,dict(seed=seed,arm=arm,sha256=h,parent=reg['inputs'][f'models/predictive_{seed}.pt'],registration=sha(ROOT/'protocol.json'),
                training=3000,batch=24,source_windows=72000,alternative_plans=720000,batches_sha256=batch_sha.hexdigest(),chosen=win,
                validation=scores,heldout=external,gradient=audit,scale=net.timing.scale.cpu().tolist(),wall_seconds=time.monotonic()-start,
                sources={n:sha(Path(__file__).with_name(n)) for n in ('train.py','metric.py')}))
            print('SEALED',seed,arm,win,external['fixed'],flush=True)
    (ROOT/'fit.complete').write_text('8 frozen ACT continuations; 2 separate archived parents\n')
if __name__=='__main__':run()
