"""Fit and select all architectures on disjoint recorded episodes."""
import hashlib,json,time
import numpy as np
import torch
from study import DATA,ROOT,H,K,PathActor,frozen,image,words,marginal,sha,dump

class Bank:
    def __init__(self,rows,vision):
        self.rows=rows;self.start=[];self.length=[];self.task=[]
        fields={k:[] for k in ('raw','a','q')};off=0
        for row in rows:
            with np.load(DATA/'episodes'/row['file']) as sample:
                n=len(sample['q']);assert n>=K and sample['raw'].shape==(n,17,32)
                self.start.append(off);self.length.append(n);self.task.append(row['task']);off+=n
                for k in fields:fields[k].append(sample[k])
        self.d={k:torch.from_numpy(np.concatenate(a)).cuda() for k,a in fields.items()};del fields
        self.start=np.array(self.start);self.length=np.array(self.length);self.task=np.array(self.task)
        with torch.no_grad():
            z=self.d['raw']
            for i in range(0,len(z),128):z[i:i+128]=vision(z[i:i+128].float()).half()
    def indices(self,ids,offset):
        begin=torch.as_tensor(self.start[ids],device='cuda');t=begin+torch.as_tensor(offset,device='cuda')
        h=torch.maximum(t[:,None]+torch.arange(-H-1,K,device='cuda'),begin[:,None]);return h,begin
    def sample(self,ids,offset,text,a):
        h,b=self.indices(ids,offset);d=self.d
        return d['raw'][h].float(),d['q'][h],d['a'][(h-1).clamp_min(0)]*(h>b[:,None])[:,:,None],text[self.task[ids]],(d['a'][h[:,H+1:]]-a.am)/a.astd
    def calib(self):
        ids=np.arange(len(self.rows));offs=(np.random.default_rng(46291).random(len(ids))*(self.length-K+1)).astype(int);return ids,offs

@torch.no_grad()
def chart(bank,a):
    y=[]
    for first,n in zip(bank.start,bank.length):
        u=((bank.d['a'][first:first+n]-a.am)/a.astd).unfold(0,K,5).transpose(-1,-2).reshape(-1,140)
        y.append(u)
    x=torch.cat(y).double();center=x.mean(0);cov=(x-center).T@(x-center)/(len(x)-1)
    vals,basis=torch.linalg.eigh(cov);basis=basis.flip(1).to(torch.float32);center=center.float()
    y=x[::31].float();err=float((((y-center)@basis)@basis.T+center-y).abs().max())
    if err>5e-5:raise ValueError(f'Lossy initial action token {err}')
    return basis,center,dict(source_training_windows=len(x),all_axes=140,max_projection_error=err,smallest_eigenvalue=float(vals[0]),largest_eigenvalue=float(vals[-1]))
@torch.no_grad()
def assess(net,bank,text,a,threshold=None):
    ids,offs=bank.calib();costs=[];scores=[];tokens=[];turns=[]
    for start in range(0,len(ids),24):
        ii=ids[start:start+24];cc,ss,tt,zz=net(bank.sample(ii,offs[ii],text,a),a)
        costs.append(cc.cpu().numpy());scores.append(ss.cpu().numpy());tokens.append(zz[:,0].cpu().numpy());turns.append(tt.cpu().numpy())
    c=np.concatenate(costs);s=np.concatenate(scores);z=np.concatenate(tokens);turn=np.concatenate(turns)
    def phase(bias):return np.argmax(np.c_[s>=bias,np.ones(len(s),bool)],1)+6
    if threshold is None:
        grid=np.linspace(-3,3,41);threshold=float(min(grid,key=lambda b:(abs(phase(b).mean()-10),abs(b),b))) if net.mode!='fixed' else 0.
    selected=phase(threshold) if net.mode!='fixed' else np.full(len(c),10)
    vals=np.linalg.svd(z-z.mean(0),compute_uv=False)**2;prob=vals/vals.sum()
    return dict(episodes=len(ids),threshold=threshold,selected=float(c[np.arange(len(c)),selected-6].mean()),fixed=float(c[:,4].mean()),
                phase_mean=float(selected.mean()),phase_hist=np.bincount(selected-6,minlength=9).tolist(),effective_token_rank=float(np.exp(-np.sum(prob*np.log(prob+1e-16)))),
                turn_mean=float(turn.mean()),turn_std=float(turn.std()))
def gradient_audit(net,cost,scores,tokens,method):
    names=['cam','mix','enc','dec','feedback'];out={}
    for route,loss in [('clock',marginal(cost.detach(),scores,method) if method!='fixed' else scores.sum()*0),
                       ('motor',marginal(cost,scores.detach(),method))]:
        params=[p for name in names for p in getattr(net,name).parameters()]
        grads=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
        i=0;r={}
        for name in names:
            n=len(list(getattr(net,name).parameters()));g=grads[i:i+n];i+=n
            r[name]=float(sum((v.square().sum() for v in g if v is not None),loss.new_zeros(())).sqrt())
        out[route]=r
    return out
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    spec=json.loads((ROOT/'protocol.json').read_text())
    for file,expected in spec['inputs'].items():
        if sha(ROOT/'inputs'/file)!=expected:raise ValueError(file)
    assert sha(DATA/'design.json')==spec['inputs']['design.json']
    design=json.loads((DATA/'design.json').read_text())['splits'];text=words();vision=image()
    train,val,held=[Bank(design[k],vision) for k in ('train','validation','unseen')]
    print('episodes',list(map(lambda b:len(b.rows),[train,val,held])),flush=True)
    for seed in spec['seeds']:
        actor=frozen(seed);basis,mean,parity=chart(train,actor)
        for method in ('geometry','direct','fixed'):
            tag=f'{method}_{seed}';dst=ROOT/'models'/(tag+'.pt');receipt=dst.with_suffix('.json')
            if receipt.exists():continue
            rng=np.random.default_rng(81351+seed);torch.manual_seed(seed)
            net=PathActor(method,basis,mean).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.0002)
            generator=hashlib.sha256();best=float('inf');checks={};scores={};start=time.monotonic()
            for step in range(1,1501):
                ids=rng.integers(0,len(train.rows),24);offset=(rng.random(24)*(train.length[ids]-K+1)).astype(int)
                generator.update(np.stack([ids,offset]).astype('<i8').tobytes());pack=train.sample(ids,offset,text,actor)
                cost,logit,_,token=net(pack,actor);obj=marginal(cost,logit,method)
                if step in (1,750,1500):checks[step]=gradient_audit(net,cost,logit,token,method)
                if not torch.isfinite(obj):raise ValueError('Invalid training loss')
                opt.zero_grad(set_to_none=True);obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                if step%250==0:print(tag,step,float(obj.detach()),flush=True)
                if step%500==0:
                    item=assess(net,val,text,actor);scores[step]=item
                    if item['selected']<best:
                        best=item['selected'];chosen=step;tmp=dst.with_suffix('.part')
                        torch.save(dict(state=net.state_dict(),mode=method,threshold=item['threshold']),tmp);tmp.replace(dst)
            chosen_ck=torch.load(dst,weights_only=True);net.load_state_dict(chosen_ck['state'])
            dump(receipt,dict(sha256=sha(dst),parent=spec['inputs'][f'predictive_{seed}.pt'],camera=spec['inputs']['predictive.pt'],seed=seed,method=method,
                mixed_dims=192,token_dims=140,updates=1500,windows=36000,forward_plan_candidates=360000,validation=scores,selected=chosen,
                minibatches=generator.hexdigest(),gradient=checks,chart=parity,heldout=assess(net,held,text,actor,chosen_ck['threshold']),registration=sha(ROOT/'protocol.json'),
                sources={f:sha(ROOT/'code'/f) for f in ('study.py','fit.py','policy.py','straight_model.py')},seconds=time.monotonic()-start))
            print('sealed',tag,chosen,flush=True)
    (ROOT/'fit.complete').write_text('9 matched actor/token/clock fits\n')
if __name__=='__main__':main()
