"""Supervise a query-time bandwidth choice with measured counterfactual action costs."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from risk import GAINS,RiskRouter

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(p,o):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(o,indent=2,allow_nan=False));tmp.replace(p)
def core(root):
    base=root/'adaptive/code';sys.path.insert(0,str(base));loader=importlib.util.spec_from_file_location('continuous_fit',base/'fit.py');module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module);return module
def windows(bank):
    rows=[];partition=[]
    for part in ('train','validation'):
        for rid in bank.parts[part]:
            off,n,task=bank.episodes[rid]
            tag=int(hashlib.sha256(f'utility-held/{rid}'.encode()).hexdigest()[:8],16)
            if part=='train':ts=np.arange(tag%4,n-9,4);name=0
            else:ts=np.rint(np.linspace(0,n-10,10)[1:-1]).astype(int);name=1+tag%2
            for t in ts:rows.append((off,int(t),task));partition.append(name)
    return np.array(rows),np.array(partition)
@torch.inference_mode()
def label(bank,actor,idx):
    result=[];continuous=[];binary=[]
    for j in range(0,len(idx),96):
        X,lang,actual=bank.batch(idx[j:j+96]);x,e,_,q,_,pr=X;aa=[];gg=[];ll=[]
        for beta in GAINS:
            z=x if beta==1 else e if beta==0 else e+beta*(x-e)
            with torch.autocast('cuda',dtype=torch.bfloat16):plan=actor.plan(actor.observe(z.half().float(),q,pr,lang))[0][:,:10].float()
            cmd=actor.native(plan);err=(cmd-actual).abs();ll.append(err.mean((1,2)));aa.append(err[:,:,:6].mean((1,2)));gg.append((cmd[:,:,6]!=actual[:,:,6]).float().mean(1))
        result.append(torch.stack(ll,1).cpu().numpy());continuous.append(torch.stack(aa,1).cpu().numpy());binary.append(torch.stack(gg,1).cpu().numpy())
    return tuple(np.concatenate(v)for v in (result,continuous,binary))
@torch.no_grad()
def predict(net,bank,idx,mode):
    outputs=[]
    for t in range(0,len(idx),96):
        X,lang,_=bank.batch(idx[t:t+96]);outputs.append(net(X,lang,mode).cpu().numpy())
    return np.concatenate(outputs)
def decision(scores,base,av,shrink):return np.argmin(base+shrink*(scores-av),axis=1)
def metrics(cost,chosen,best):
    ids=np.arange(len(cost));x=cost[ids,chosen];ref=cost[:,best];oracle=cost.min(1)
    return dict(n=len(cost),choice_counts=np.bincount(chosen,minlength=len(GAINS)).tolist(),cost=float(x.mean()),constant=float(ref.mean()),oracle=float(oracle.mean()),same_as_constant=float((chosen==best).mean()),wins=int((x<ref-1e-7).sum()),losses=int((x>ref+1e-7).sum()),regret=float((x-oracle).mean()))
def fit(root,data,assets):
    base=core(root);sys.path.insert(0,str(root/'inputs'));from policy import Actor
    bank=base.Bank(data,assets);idx,sp=windows(bank);u=root/'utility';spec=json.loads((u/'protocol.json').read_text())
    assert all(sha(u/'code'/f)==h for f,h in spec['code'].items());dest=u/'models';dest.mkdir(exist_ok=True)
    train=np.flatnonzero(sp==0);cal=np.flatnonzero(sp==1);audit=np.flatnonzero(sp==2)
    write(u/'sources.json',dict(split=sha(data/'design.json'),training_windows=len(train),calibration_windows=len(cal),audit_windows=len(audit),fit_episodes=len(bank.parts['train']),audit_source_info='Original validation episode IDs split by deterministic hash of entire episode. Eight equally spaced queries per episode; no test task or new native start enters fitting.',source_index_digest=hashlib.sha256(idx.tobytes()+sp.tobytes()).hexdigest()))
    for seed in (11,22):
        act=Actor().eval().cuda();ck=root/'inputs'/f'ema_{seed}.pt';act.load_state_dict(torch.load(ck,map_location='cuda',weights_only=True));p=u/f'costs_{seed}.npz'
        if p.exists():
            with np.load(p)as f:assert np.array_equal(f['idx'],idx);cost=f['native_cost']
        else:
            cost,arm,grip=label(bank,act,idx);tmp=p.with_suffix('.part')
            with tmp.open('wb')as f:np.savez_compressed(f,idx=idx,partition=sp,gains=GAINS,native_cost=cost,arm=arm,gripper_error=grip)
            tmp.replace(p)
        global_base=cost[cal].mean(0);best=int(np.argmin(global_base));source_prior=cost[train].mean(0);source_prior=source_prior-source_prior.mean();scale=float(np.quantile(np.ptp(cost[train],axis=1),.80));scale=max(scale,.002)
        grouped={t:train[idx[train,2]==t]for t in np.unique(idx[train,2])};opportunities={}
        for t,ids in grouped.items():
            extent=np.ptp(cost[ids],axis=1);opportunities[t]=ids[extent>=np.quantile(extent,.65)]
        tasks=sorted(grouped);targets=torch.from_numpy(cost).cuda();st=time.time()
        for kind in ('visual','sensor'):
            path=dest/f'{kind}_{seed}.pt';receipt=path.with_suffix('.json')
            if receipt.exists():continue
            torch.manual_seed(seed);gen=np.random.default_rng(seed*233);net=RiskRouter().cuda();net.prior.copy_(torch.from_numpy(source_prior).cuda());net.spread.fill_(scale);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.025)
            winner=None;timeline=[]
            for step in range(1,1601):
                sample=[int(gen.choice(opportunities[t]if j%2 else grouped[t]))for j,t in enumerate(gen.choice(tasks,96))];X,lang,_=bank.batch(idx[sample]);pred=net(X,lang,kind);y=targets[sample];relative=(y-y.mean(1,keepdim=True))/scale
                normalized=(pred-pred.mean(1,keepdim=True))/scale
                regression=F.smooth_l1_loss(normalized,relative);risk=(torch.softmax(-normalized/.35,dim=1)*(y-y.min(1,keepdim=True).values)/scale).sum(1).mean()
                loss=regression+.18*risk;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                if step%200==0:
                    pred_cal=predict(net,bank,idx[cal],kind);av=pred_cal.mean(0);choices=[]
                    for shrink in (0.,.25,.5,1.):
                        choice=decision(pred_cal,global_base,av,shrink);choices.append((float(cost[cal,choice].mean()),shrink))
                    value,k=min(choices);timeline.append([step,value,k])
                    if winner is None or value<winner[0]:
                        winner=(value,k,step,av.copy());tmp=path.with_suffix('.part');torch.save(net.state_dict(),tmp);tmp.replace(path)
                    print(seed,kind,step,round(value,6),k,round(time.time()-st,1),flush=True)
            net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));value,shrink,step,av=winner;cc=decision(predict(net,bank,idx[cal],kind),global_base,av,shrink);aa=decision(predict(net,bank,idx[audit],kind),global_base,av,shrink)
            write(receipt,dict(seed=seed,kind=kind,weights=sha(path),cost_table=sha(p),motor=sha(ck),protocol=sha(u/'protocol.json'),global_mean=global_base.tolist(),mean_prediction=av.tolist(),shrink=float(shrink),chosen_step=step,best_constant_index=best,gains=GAINS,calibration=metrics(cost[cal],cc,best),audit=metrics(cost[audit],aa,best),timeline=timeline,source_frequency=(np.bincount(cc,minlength=len(GAINS))/len(cc)).tolist()))
            np.savez_compressed(dest/f'{kind}_{seed}_held.npz',calibration_rows=cal,calibration_choice=cc,audit_rows=audit,audit_choice=aa)
    (u/'fit.complete').write_text(sha(u/'sources.json')+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('assets',type=Path);a=p.parse_args();fit(a.root,a.data,a.assets)
