"""Does the sensory forecast actually depend on the order of its proposed actions?"""
from collections import defaultdict
import hashlib,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from train import unpack
from bank import Bank
from fit import OUT,init,raw_motion,source_bank,record
from residual import Residual
from direction_fit import DirectionResidual
def compare(rows,keys):
    result={}
    task=np.array([r[0] for r in rows])
    error=np.asarray([r[1:] for r in rows])
    independent=np.array([error[task==k].mean(0) for k in sorted(set(task))])
    bootstrap=np.random.default_rng(392).integers(len(independent),size=(5000,len(independent)))
    for i,key in enumerate(keys):
        effect=independent[:,i]-independent[:,0]
        result[key]=dict(task_equal_mse=float(independent[:,i].mean()),change_vs_intact=float(effect.mean()),task_interval=np.quantile(effect[bootstrap].mean(-1),[.025,.975]).tolist())
    return dict(tasks=len(independent),windows=len(rows),results=result)
def main(order_only=False):
    bank=Bank();raw_motion(bank);task=np.zeros(len(bank.q),int)
    for lo,hi,_,_,k,_ in bank.roster:task[lo:hi]=k
    basis=jnp.asarray(np.linalg.qr(np.random.default_rng(1842).standard_normal((64,8)))[0].astype('f'))
    out=OUT/('forecast_order' if order_only else 'forecast_audit');out.mkdir(exist_ok=True)
    for seed in (11,22,33):
      for kind,model_type,folder,b in [('magnitude',Residual,OUT,None),('direction',DirectionResidual,OUT/'direction',basis)]:
        path=out/f'{kind}_{seed}.json'
        if path.exists():continue
        idx,src,prior,ages,teacher=source_bank(bank,seed,b);select=np.flatnonzero(~src);ii=idx[select]
        model,_=init(seed,'sensory',model_type);g,p,r=nnx.split(model,nnx.Param,...)
        ck=folder/'runs'/f'sensory_{seed}'/'step4800.msgpack';p=unpack(ck.read_bytes(),p)
        @jax.jit
        def produce(p,obs,old,age,noise):
            m=nnx.merge(g,p,r);rgb,q,d,ids,valid=obs
            pref,mask,s=m.encode(m.base.spatial(rgb),q,d,ids,valid,old,age)
            one=noise-m.base.velocity(pref,mask,noise,jnp.ones(len(q)))
            return s,one,m.base.sample(pref,mask,noise,4)
        @jax.jit
        def predictor(p,s,plan):return nnx.merge(g,p,r).forecast(s,plan)
        hidden=[];one=[];four=[];n=32;randoms=np.random.default_rng(seed+219)
        for k in range(0,len(ii),n):
            sl=select[k:k+n];jj=np.pad(sl,(0,n-len(sl)),mode='edge')
            v=produce(p,bank.observation(idx[jj]),prior[jj],ages[jj],randoms.standard_normal((n,10,32),'f'))
            for lst,vals in zip((hidden,one,four),v):lst.append(np.array(vals)[:len(sl)])
        hidden=np.concatenate(hidden);one=np.concatenate(one);four=np.concatenate(four)
        labels=task[ii];donor=np.arange(len(ii))
        for k in np.unique(labels):
            inds=np.flatnonzero(labels==k);order=np.random.default_rng(691+int(k)).permutation(inds);donor[order]=np.roll(order,1)
        result={}
        for mode,plan in [('one-flow-step',one),('four-flow-steps',four)]:
            alts={'intact':plan,'reversed':plan[:,::-1].copy(),'other_window_same_task':plan[donor]}
            if order_only:
                first=plan.copy();first[:,:4]=first[:,:4][:,::-1]
                tail=plan.copy();tail[:,4:]=tail[:,4:][:,::-1]
                alts={'intact':plan,'reverse_first_four':first,'reverse_unused_tail':tail}
            errors=[]
            for name,x in alts.items():
                preds=[np.asarray(predictor(p,hidden[i:i+n],x[i:i+n])) for i in range(0,len(ii),n)]
                errors.append((np.concatenate(preds)-teacher[select])**2)
            if order_only:np.testing.assert_array_equal(errors[0],errors[2])
            for dims,sl in [('camera',slice(None,-8)),('robot',slice(-8,None))]:
                result[mode+'/'+dims]=compare(list(zip(labels,*[a[:,sl].mean(1) for a in errors])),list(alts))
        record(path,dict(seed=seed,variant=kind,weights=hashlib.sha256(ck.read_bytes()).hexdigest(),result=result))
    (out/'complete').touch()
if __name__=='__main__':
    import sys
    main('--order-only' in sys.argv)
