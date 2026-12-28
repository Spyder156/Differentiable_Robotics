"""Hold the optical coefficient fixed, add a teacher constraint on genuine physical increments."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from study import Data, SEEDS, initial, validation, warm, task_loss, penalties, distance, sha, write, snapshot, norm_grad

def preserve(v,teacher):
    losses=[]
    for lag in (1,4):
        delta=v[:,:,lag:]-v[:,:,:-lag]
        target=(teacher[:,:,lag:]-teacher[:,:,:-lag]).mean(1,keepdim=True)
        losses.append(distance(delta-target).mean()/lag)
    return (losses[0]+losses[1])/2

def calibration(r,ds,s):
    p=r/'models'/f'preserve_gradient_{s}.json'
    if p.exists():return json.loads(p.read_text())
    net,tail=initial(r,s,True);pars=list(tail.parameters());rows=[]
    for row in json.loads((r/'models'/f'gradient_{s}.json').read_text())['source_batches']:
        ids=np.array(row['indices']);v=ds.visual(ids,tail);teacher=ds.visual(ids,None);l=preserve(v,teacher);g=torch.autograd.grad(l,pars,retain_graph=True);gn=norm_grad(g)
        loss=task_loss(ds,ids,ds.motor(ids,net,v));a=torch.autograd.grad(loss,pars);an=norm_grad(a)
        assert gn>0 and abs(an/row['norm']['action']-1)<.03
        rows.append(dict(indices=ids.tolist(),retention_gradient=gn,action_gradient=an,retention_loss=float(l.detach()),cosine=float(sum((x*y).sum() for x,y in zip(a,g))/(an*gn))))
    out=dict(coefficient=float(np.median([v['action_gradient']/v['retention_gradient'] for v in rows])),rows=rows);write(p,out);return out

def fit(r,ds,s,m):
    tag=f'{m}_{s}';p=r/'models'/tag
    if p.with_suffix('.json').exists():return
    begin=time.monotonic();reg=calibration(r,ds,s)['coefficient'];optical=json.loads((r/'models'/f'gradient_{s}.json').read_text())['weights']['selective'] if m=='signal_optical' else 0.
    net,tail=initial(r,s,True);rng=np.random.default_rng(s);opt=torch.optim.AdamW([dict(params=net.parameters(),lr=.00012),dict(params=tail.parameters(),lr=.000009)],weight_decay=.005)
    best=1e9;va=[];grad=[];trend=[]
    for t in range(451):
        if t%150==0:
            net.eval();score,th,mm=validation(ds,net,tail);net.train();va.append(dict(step=t,score=score,threshold=th,macro=mm))
            if score<best:best=score;chosen=t;bth=th;snapshot(r,net,tail,p.with_suffix('.best.pt'))
        if t==450:break
        ids=ds.sample(rng);v=ds.visual(ids,tail);teacher=ds.visual(ids,None);sup=task_loss(ds,ids,ds.motor(ids,net,v));pkeep=preserve(v,teacher);optic=penalties(v)['selective']
        loss=sup+reg*pkeep+optical*optic;opt.zero_grad();loss.backward()
        if t in (0,149,449):
            gs={k:norm_grad([p.grad for p in block.parameters()]) for k,block in [('motor',net.gru),('transformer',tail.block),('cls',tail.cls),('grid',tail.grid),('norm',tail.norm)]}
            assert min(gs.values())>0;grad.append(dict(step=t,grad=gs))
        nn.utils.clip_grad_norm_(net.parameters(),2);nn.utils.clip_grad_norm_(tail.parameters(),1);opt.step()
        if t%25==0:trend.append([t,float(sup.detach()),float(pkeep.detach()),float(optic.detach())])
    snapshot(r,net,tail,p.with_suffix('.pt'))
    write(p.with_suffix('.json'),dict(mode=m,seed=s,calibration=reg,optical=optical,chosen=chosen,threshold=th,best_threshold=bth,validation=va,gradients=grad,training=trend,seconds=round(time.monotonic()-begin,2),selected_sha=sha(p.with_suffix('.best.pt')),fixed_sha=sha(p.with_suffix('.pt'))))
    print(tag,'seconds',round(time.monotonic()-begin,1),flush=True)

def run(r):
    ds=Data(r);modes=('signal','signal_optical')
    for s in SEEDS:
        for m in modes:fit(r,ds,s,m)
    arms={f'{m}_{s}':json.loads((r/'models'/f'{m}_{s}.json').read_text()) for s in SEEDS for m in modes}
    write(r/'retention_fit_lock.json',dict(arms={k:{n:v[n] for n in ('fixed_sha','selected_sha','chosen','threshold','best_threshold','calibration','optical')} for k,v in arms.items()},data=sha(r/'data_lock.json'),protocol=sha(r/'code/RETENTION_PROTOCOL.md'),program=sha(Path(__file__)),time=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
