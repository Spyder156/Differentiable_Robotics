"""Fit matched ordered action losses on nominal or student-visited source states."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import torch
from torch.nn import functional as F
from register import FAMILIES,KINDS,SEEDS,sha,write
from native_collect import key

class Data:
    def __init__(self,root,spec,assets):
        self.rows={};self.windows={};self.counts=[]
        with np.load(assets/'text_clip.npz')as f:self.language=torch.from_numpy((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).float().cuda()
        for c in spec['source']:
            k=key(c);eligible={}
            for arm in ('expert','mixed'):
                path=root/c['split']/(k+'_'+arm+'.npz')
                with np.load(path)as f:
                    self.rows[k,arm]=tuple(torch.as_tensor(f[n],device='cuda')for n in ('z','q','previous','applied','fresh'))+(int(f['task_id']),)
                    active=f['is_teacher'];takeover=np.flatnonzero(f['takeover']);a=f['applied'];prev=f['previous'];assert np.array_equal(prev[1:],a[:-1]) and np.array_equal(prev[0],np.zeros(7,'f'))
                    moves=f['teacher_call'];fresh=f['fresh'];p=None;age=0
                    for t in range(len(a)):
                        if moves[t]:p=fresh[t];age=0
                        if active[t]:assert np.array_equal(a[t],p[age]);age+=1
                times=[t for t in range(len(active)-23)if np.all(active[t:t+24])and(arm=='expert' or np.any((takeover<=t)&(t<=takeover+24)))]
                eligible[arm]=times
            n=min(48,len(eligible['expert']),len(eligible['mixed']))//2*2
            rng=np.random.default_rng(int(hashlib.sha256(k.encode()).hexdigest()[:8],16));a=rng.choice(eligible['expert'],n,False);b=rng.choice(eligible['mixed'],n,False)
            self.counts.append(dict(key=k,split=c['split'],windows=n,labels=n*24,expert_options=len(eligible['expert']),corrective_options=len(eligible['mixed'])))
            prior=[(k,'expert',int(t))for t in a];offset=n//2
            self.windows.setdefault((c['split'],'expert'),[]).extend(prior)
            self.windows.setdefault((c['split'],'corrective'),[]).extend(prior[:offset]+[(k,'mixed',int(t))for t in b[offset:]])
            self.windows.setdefault((c['split'],'validation_mixed'),[]).extend([(k,'mixed',int(t))for t in b])
    def materialize(self,key):
        # Keep identical per-group counts and example ordering in both training branches.
        rows=[]
        for k,arm,t in self.windows[key]:
            z,q,prev,a,fresh,task=self.rows[k,arm];idx=torch.arange(t-4,t+24,device='cuda').clamp_min(0);future=torch.arange(t,t+24,device='cuda')
            rows.append((z[idx],q[idx],prev[idx],self.language[task],a[future],fresh[future,:18]))
        return tuple(torch.stack(x) for x in zip(*rows))

def loss(net,b,kind):
    z,q,prev,text,actions,fresh=b;s,d,token,m=net.observe(z.float(),q,prev,text);p,chosen=net.distribution(s,d,kind)
    pred=net.trajectories(token,m,net.cuts);target=(actions-net.am)/net.ast
    er=F.smooth_l1_loss(pred,target[:,None].expand_as(pred),reduction='none');exe=.75*er[...,:6].mean((-2,-1))+.25*er[...,6].mean(-1)
    # Distill all 18 future controls, first at the guaranteed launch, then at every candidate launch weighted by its causal stop probability.
    target=(fresh-net.am)/net.ast;err=F.smooth_l1_loss(token,target,reduction='none')
    issue=.75*err[...,:6].mean((-2,-1))+.25*err[...,6].mean(-1);proposal=.5*(issue[:,0]+(p*issue[:,net.cuts]).sum(1))
    return ((p*exe).sum(1)+.50*proposal).mean(),chosen

def fit(root,cold,assets):
    sys.path.insert(0,str(cold/'code'));from study import Policy
    spec=json.loads((root/'protocol.json').read_text());ds=Data(root,spec,assets);write(root/'sampling.json',dict(counts=ds.counts,windows={str(k):v for k,v in ds.windows.items()}))
    n=spec['budget']['updates'];bs=spec['budget']['batch'];dst=root/'models';dst.mkdir(exist_ok=True)
    data={k:ds.materialize(k)for k in [('source',a) for a in FAMILIES]+[('validation','expert'),('validation','validation_mixed')]};del ds
    for seed in SEEDS:
        src=cold/'models'/f'full_coverage_{seed}.pt';ck=torch.load(src,map_location='cuda',weights_only=True)
        for kind in KINDS:
            for arm in FAMILIES:
                name=f'{arm}_{kind}_{seed}';path=dst/(name+'.pt')
                if path.with_suffix('.json').is_file():continue
                torch.manual_seed(seed);rng=np.random.default_rng(seed);ds=data['source',arm]
                net=Policy({k:ck[k]for k in ('zm','zs','qm','qs','am','ast')},512).cuda();net.load_state_dict(ck);net.train();opt=torch.optim.AdamW(net.parameters(),lr=spec['budget']['optimizer_lr'],weight_decay=.005)
                for i in range(n):
                    idx=torch.from_numpy(rng.integers(len(ds[0]),size=bs)).cuda()
                    l,_=loss(net,tuple(d[idx]for d in ds),kind);opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step()
                net.eval();metrics={}
                with torch.no_grad():
                    for val in ('expert','validation_mixed'):
                        v=data['validation',val];results=[];cuts=[]
                        for i in range(0,len(v[0]),16):
                            b=tuple(d[i:i+16]for d in v);l,ch=loss(net,b,kind);results.extend([float(l)]*len(ch));cuts.extend(ch.tolist())
                        metrics[val]={'loss':float(np.mean(results)),'mean_cut':float(np.mean(cuts)),'windows':len(cuts)}
                tmp=path.with_suffix('.part');torch.save(net.state_dict(),tmp);tmp.replace(path)
                write(path.with_suffix('.json'),dict(model=name,source_checkpoint=sha(src),protocol=sha(root/'protocol.json'),sampling=sha(root/'sampling.json'),model_sha=sha(path),budget=spec['budget'],source_validation=metrics));print(name,metrics,flush=True)
    (root/'fit.complete').write_text(sha(root/'sampling.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cold',type=Path);p.add_argument('assets',type=Path);a=p.parse_args();fit(a.root,a.cold,a.assets)
