"""Train exactly on the causal distribution that the robot will execute."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from model import CONTEXT,MAX,TICKS,Segmental
from train import Bank,evaluate,freeze,source_stats


@torch.no_grad()
def executed(model,bank,stats,text,kind):
    rng=np.random.default_rng(957);rows=[]
    for i in range(0,len(bank.rows),24):
        ids=np.arange(i,min(i+24,len(bank.rows)));offsets=np.array([rng.integers(n-CONTEXT-TICKS+1) for n in bank.size[ids]])
        x,q,prev,lang,truth=bank.read(ids,offsets,stats,text)
        motor,g,_=model.outputs(x,q,prev,lang,kind)
        t=torch.arange(TICKS,device='cuda')[:,None]+torch.arange(MAX,device='cuda')
        err=(motor-truth[:,t.clamp(max=TICKS-1)]).abs().mean(-1).cumsum(-1)
        all_costs=err[:,model.starts,model.lengths].sum(-1)/TICKS
        prior=model.log_prior(g).exp();torch.testing.assert_close(prior.sum(1),torch.ones(len(ids),device='cuda'),atol=2e-5,rtol=2e-5)
        mean=(prior*all_costs).sum(1);oracle=all_costs.min(1).values
        ent=-(prior*prior.clamp_min(1e-15).log()).sum(1)
        for j,row in enumerate(ids):
            rows.append(dict(id=bank.rows[row]['id'],task=int(bank.task[row]),mean=float(mean[j]),oracle=float(oracle[j]),partition_entropy=float(ent[j])))
    return dict(rows=rows,macro={k:float(np.mean([np.mean([r[k] for r in rows if r['task']==t]) for t in np.unique(bank.task)])) for k in ('mean','oracle','partition_entropy')})


def run(base,root,initial,code,textfile):
    sys.path.insert(0,str(code));from straight_model import VisualEncoder
    root.mkdir(exist_ok=True,parents=True)
    split=json.loads((base/'design.json').read_text())['splits'];steps=6000;seeds=[11,22,33]
    spec=dict(steps=steps,seeds=seeds,arms=['signed_full','direct_full','signed_stop','direct_stop'],
        source='Guarded temporally straightened small visual encoder, same frozen source checkpoint as the original segment learner, then train jointly.',
        objective='Exact expected demonstration cost under the causal online stopping policy. Sum probability times cost over every one of the 489 valid four-cut partitions. There is no posterior that can borrow a future action to select a favorable path.',
        paired='Same seeds, windows, optimizer and motor shape. Stopped variants detach the recurrent observation before computing the hazard. The motor loss still trains the encoder; the isolated timing gradient into it must be zero.',
        inference='Evaluate exact random-policy expected native-command MAE in replay, the previous deterministic median clock, same-weights fixed8, and actual stochastic/median native rollouts. No future observation is provided to the hazard.',
        initial_sha=sha256(initial.read_bytes()).hexdigest(),source_sha=sha256((base/'design.json').read_bytes()).hexdigest())
    freeze(root/'protocol.json',spec)
    train=Bank(base,split['train']);val=Bank(base,split['validation']);test=Bank(base,split['unseen']);stats=source_stats(train)
    with np.load(textfile) as f:
        w=torch.as_tensor(f['tokens'],dtype=torch.float32,device='cuda');mask=torch.as_tensor(f['mask'],device='cuda').bool()
        text=(w*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    initial_ck=torch.load(initial,map_location='cpu',weights_only=True)
    for seed in seeds:
        for variant in spec['arms']:
            key=f'{variant}_{seed}';receipt=root/(key+'.json')
            if receipt.is_file():continue
            kind,route=variant.split('_');torch.manual_seed(seed);rng=np.random.default_rng(seed+918)
            enc=VisualEncoder(False);enc.load_state_dict(initial_ck['encoder']);model=Segmental(enc,text.size(-1)).cuda()
            opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=3e-5),dict(params=[p for n,p in model.named_parameters() if not n.startswith('encoder.')],lr=3e-4)],weight_decay=.005)
            tic=time.monotonic();checks=[];last=None
            for step in range(1,steps+1):
                ids=rng.integers(len(train.rows),size=48);off=(rng.random(len(ids))*(train.size[ids]-CONTEXT-TICKS+1)).astype(int)
                x,q,prev,lang,target=train.read(ids,off,stats,text)
                h,_=model.state(x,q,prev,lang)
                motor=model.motor(h[:,CONTEXT:]).reshape(-1,TICKS,MAX,7)
                g=model.hazard(h if route=='full' else h.detach(),kind)[:,CONTEXT:]
                probs=model.log_prior(g).exp();costs=model.costs(motor,target)
                loss=(probs*costs).sum(1).mean()
                if step in (1,500,steps):
                    timing=(probs*costs.detach()).sum(1).mean()
                    grads=torch.autograd.grad(timing,[model.encoder.lift.weight,model.mix.weight_ih_l0,model.plane.weight],allow_unused=True,retain_graph=True)
                    checks.append(dict(step=step,loss=float(loss.detach()),timing_grad=[0 if g is None else float(g.norm()) for g in grads]))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                if step%1500==0:print(key,step,float(loss.detach()),flush=True)
            v=evaluate(model,val,stats,text,kind);t=evaluate(model,test,stats,text,kind)
            summary=executed(model,test,stats,text,kind)
            previous_path=root.parent/f'{kind}_{seed}.pt'
            prev_ck=torch.load(previous_path,map_location='cuda',weights_only=True)
            prev=Segmental(VisualEncoder(False),text.size(-1)).cuda().eval();prev.load_state_dict(prev_ck['weights'])
            baseline=executed(prev,test,stats,text,kind)
            dest=root/(key+'.pt');tmp=dest.with_suffix('.part');torch.save(dict(weights=model.state_dict(),kind=kind,variant=variant,seed=seed,stats=stats,lang_dim=text.size(-1)),tmp);tmp.replace(dest)
            report=dict(kind=kind,variant=variant,seed=seed,seconds=time.monotonic()-tic,timing_gradient=checks,validation=v,test=t,stochastic=summary,original_marginal=baseline,sha=sha256(dest.read_bytes()).hexdigest())
            tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(receipt)
            print(key,'executed',summary['macro'],'prior objective',baseline['macro'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('base','root','initial','code','text'):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.base,a.root,a.initial,a.code,a.text)
