"""Supervised policy improvement on returns of actually visited states."""
import argparse
import numpy as np
import torch
from torch import nn
from extensions import EXT,cohort
from fit import CHECKS,load,curves,macro,common_step,freeze_state
from policy import PaceHead
from register import ROOT,seal,sha


def donor():
    source=ROOT/'learned/branches';tapes={}
    for c in cohort('donor'):
        f=source/(c['id']+'_fixed-weighted11.npz')
        with np.load(f)as z:
            assert str(z['id'])==c['id'];a=z['choice'][z['offer']]
            assert len(a) and min(a)>=0 and max(a)<=2
        tapes[c['id']]=dict(tape=a.tolist(),sha256=sha(f))
    seal(EXT/'tapes.json',tapes)


def load_iteration(name, directory=EXT, roster=cohort, return_ids=False):
    xs=[];ys=[];tasks=[];rows=[];raw=[]
    for c in roster(name):
        keys=('normal','slow','hold')
        fps=[directory/name/'branches'/(c['id']+'_'+a+'.npz')for a in keys];raw.extend(sha(p)for p in fps)
        observations=[];outcomes=[];truth=[];off=[];exact=True
        for f in fps:
            with np.load(f)as z:
                at=int(z['fork']);before=at if at>=0 else int(z['steps'])
                view=dict(x=z['decision_x'],start=z['initial'],physics=z['fork_physics'],q=z['q'][:before+1],
                          img=z['front_hash'][:before+1],wrist=z['wrist_hash'][:before+1],commands=z['a'][:before],
                          launches=z['launch'][z['launch']<before],plans=z['proposal'][z['launch']<before],phase=z['phase'][:before])
                observations.append(view);outcomes.append(int(z['goal']));truth.append(at);off.append(int((z['advance'][:before]!=1).sum()))
        for op in observations[1:]:
            for key,value in observations[0].items():
                if not np.array_equal(value,op[key]):exact=False
        strict=(min(truth)>=0 and len(set(truth))==1 and exact)
        rows.append(dict(id=c['id'],forks=truth,g=outcomes,exact=exact,eligible=bool(strict),upstream_non_unit_controls=off))
        if strict:
            xs.append(observations[0]['x']);ys.append(outcomes);tasks.append(c['suite']+str(c['task']))
    seal(directory/(name+'_verified.json'),dict(rows=rows,native_sha256=raw,strict=len(xs),total=len(rows)))
    data=(np.stack(xs).astype('f'),np.asarray(ys,'f'),np.asarray(tasks))
    return (*data,[r['id'] for r in rows if r['eligible']]) if return_ids else data


def run():
    torch.set_num_threads(1)
    x,g,_,_,_=load('fit')
    u,ug,_=load_iteration('on_source');v,vg,groups=load_iteration('on_validation')
    paired_fit(x,g,[('nominal_refit',x,g),('coverage_refit',u,ug)],v,vg,groups,EXT,
               dict(registration=sha(EXT/'protocol.json'),new_source=sha(EXT/'on_source_verified.json'),
                    new_validation=sha(EXT/'on_validation_verified.json'),original_rows=len(g),new_source_rows=len(ug),new_val_rows=len(vg)))


def paired_fit(x,g,alternatives,v,vg,groups,directory,receipts):
    # Keep precisely the original nominal-source scaler for both competing continuations.
    original=torch.load(ROOT/'heads.pt',map_location='cpu',weights_only=True)['weighted11']
    mean,scale=original['mean'],original['scale']
    def norm(a):return ((torch.from_numpy(a)-mean)/scale).clamp(-5,5)
    train=norm(x);val=norm(v)
    out={};result={};sweeps={};snapshots={};individual={};quant=np.random.default_rng(11).random((max(CHECKS),32))
    for key,alternative,eg in alternatives:
        extra=norm(alternative)
        torch.manual_seed(11);net=PaceHead(len(mean));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
        # Both arms start from the exact frozen behavior policy and receive 480 equally sized additional updates.
        net.load_state_dict(original['state'])
        w=1+4*np.ptp(g,1);z=1+4*np.ptp(eg,1)
        left=np.searchsorted(np.cumsum(w)/w.sum(),quant[:,:16]);right=np.searchsorted(np.cumsum(z)/z.sum(),quant[:,16:])
        best=None;sweeps[key]=[];snapshots[key]={}
        for i,(ii,jj)in enumerate(zip(left,right),1):
            xx=torch.cat([train[ii],extra[jj]]);target=np.r_[g[ii],eg[jj]];y=torch.from_numpy(target[:,1:]-target[:,0,None])
            loss=nn.functional.mse_loss(net(xx),y);opt.zero_grad();loss.backward();opt.step()
            if i not in CHECKS:continue
            snapshots[key][i]=freeze_state(net,mean,scale)
            with torch.no_grad():pred=net(val).numpy()
            mse=macro(((pred-(vg[:,1:]-vg[:,0,None]))**2).mean(1),groups)
            for p,perf,_ in curves(vg,groups,pred):
                sweeps[key].append(dict(step=i,price=p,mse=mse,**perf))
                crit=(perf['task_macro'],-mse,-perf['changed'],-i,-abs(p))
                if best is None or crit>best:
                    best=crit;result[key]=dict(step=i,price=p,mse=mse,**perf)
                    individual[key]=dict(**snapshots[key][i],price=p)
    tick,selected,last=common_step(tuple(snapshots),sweeps)
    for key,v in selected.items():
        out[key]=dict(**snapshots[key][tick],price=v['price'])
    for n,data in [('second_individual.pt',individual),('second_final480.pt',{k:dict(**snapshots[k][max(CHECKS)],price=v['price'])for k,v in last.items()})]:
        tmp=directory/(n+'.part');torch.save(data,tmp);tmp.replace(directory/n)
    tmp=directory/'second.part';torch.save(out,tmp);tmp.replace(directory/'second.pt')
    seal(directory/'second_lock.json',dict(weights=sha(directory/'second.pt'),old_weights=sha(ROOT/'heads.pt'),
          common_step=tick,individual=result,amendment=sha(ROOT/'equal_update_protocol.json'),**receipts,
          fit=selected,timing='Selections made before the test policy runs.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('donor','fit'))
    donor()if p.parse_args().stage=='donor'else run()
