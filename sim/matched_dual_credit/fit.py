"""Fit identical-size clock paths against native paired whole-task returns on a frozen actor."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
import argparse
import numpy as np
import torch
from model import DualActor, ActorPolicy


def bytes_sha(v):return hashlib.sha256(v).hexdigest()

def tensors_sha(parameters):
    d=hashlib.sha256()
    for k,v in sorted(parameters.items()):
        d.update(k.encode());d.update(v.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


def records(goals,logit,mask):
    with torch.no_grad():
        y=goals[mask];l=logit[mask];p=l.sigmoid();delta=y[:,0]-y[:,1]
        hard=torch.where(l>0,y[:,0],y[:,1])
        return dict(n=len(l),always_now=int(y[:,0].sum()),always_wait=int(y[:,1].sum()),opposite=int((delta!=0).sum()),
                    stochastic_goal=float((y[:,1]+p*delta).mean()),chosen_now=int((l>0).sum()),hard_goal=int(hard.sum()),logit=l.cpu().tolist())


def train(source,checkpoint,mode,device,center=True):
    model=DualActor(mode).to(device);model.load_state_dict(checkpoint['state']);model.train()
    active=[]
    for name,param in model.named_parameters():
        param.requires_grad_(name.startswith(('plan.','path.','direction.')) or name=='offset')
        if param.requires_grad:active.append(param)
    locked={k:x for k,x in model.state_dict().items() if not (k.startswith(('plan.','path.','direction.')) or k=='offset')}
    start_motor=tensors_sha(locked)
    arrays={k:torch.from_numpy(v).to(device) for k,v in source.items() if k!='id'}
    h=model.encode(*[arrays[k].float() for k in ('front','wrist','q','prev','language')]).detach()
    age=arrays['age'].long()[:,None];anchor=torch.full_like(age,h.shape[1]-1);plan=arrays['plan'].float();fit=arrays['fit'].bool();val=~fit
    assert fit.any() and val.any()
    def logits():return model.logit(h,anchor,age,plan).squeeze(1)
    with torch.no_grad():
        if center:model.offset.sub_(logits()[fit].median())
        initial_offset=float(model.offset)
        initial=logits().detach()
    goals=arrays['goals'].float();reward=goals[:,0]-goals[:,1]
    optimizer=torch.optim.AdamW(active,lr=.0005,weight_decay=0)
    candidates=[];best=(-1.,-1);winner=None;first_grad=None;gradient_error=None
    for step in range(101):
        l=logits();u=l[fit];p=u.sigmoid();p0=initial[fit].sigmoid()
        if step in (0,10,30,60,100):
            train_metrics=records(goals,l,fit);valid_metrics=records(goals,l,val)
            candidates.append(dict(step=step,fit=train_metrics,validation=valid_metrics))
            criterion=(valid_metrics['stochastic_goal'],-step)
            if criterion>best:
                best=criterion;winner={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
        if step==100:break
        utility=-(reward[fit]*p).mean()
        if step==0:
            actual=torch.autograd.grad(utility,u,retain_graph=True)[0]
            analytic=-reward[fit]*p*(1-p)/len(u)
            gradient_error=float((actual-analytic).abs().max().detach())
            assert gradient_error<2e-7
        # d KL(Bernoulli(sigmoid(u)) || Bernoulli(sigmoid(u0))) / du = p(1-p)(u-u0).
        # The exact zero at u==u0 matters: Adam can amplify rounding error on tied-return rows.
        ref=initial[fit]
        value=(p*(u-ref)+torch.nn.functional.softplus(ref)-torch.nn.functional.softplus(u)).mean()
        kl=value.detach()+((u-u.detach())*(p*(1-p)*(u-ref)).detach()).mean()
        optimizer.zero_grad(set_to_none=True);(utility+.03*kl).backward()
        if step==0:
            names=dict(model.named_parameters())
            first_grad={g:float(torch.sqrt(sum(param.grad.detach().square().sum() for n,param in names.items() if n.split('.')[0]==g and param.grad is not None))) for g in ('plan','path','direction','offset')}
        optimizer.step()
    last_fit={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    final_motor=tensors_sha({k:v for k,v in winner.items() if k in locked});assert final_motor==start_motor
    assert tensors_sha({k:v for k,v in last_fit.items() if k in locked})==start_motor
    if not torch.count_nonzero(reward[fit]):
        assert -best[1]==0 and all(v==0 for v in first_grad.values()),'Tied terminal returns must leave the clock untouched'
    model.load_state_dict(winner);final_logits=logits().detach()
    # Streaming independently recomputed source scores must match the cached full-float training path.
    score=model.scores(tuple(arrays[k].float() for k in ('front','wrist','q','prev','language')),plan,age.squeeze(1))
    assert torch.allclose(score,final_logits,atol=1e-6)
    checkpoint_bytes=io.BytesIO();torch.save(dict(mode=mode,state=winner),checkpoint_bytes)
    last_bytes=io.BytesIO();torch.save(dict(mode=mode,state=last_fit),last_bytes)
    ck=checkpoint_bytes.getvalue()
    return ck,last_bytes.getvalue(),dict(mode=mode,sha256=bytes_sha(ck),last_update_sha256=bytes_sha(last_bytes.getvalue()),
        selected=-best[1],fit_count=int(fit.sum()),validation_count=int(val.sum()),analytic_reward_gradient_max_error=gradient_error,
        initial_offset=initial_offset,
        trainable=sum(p.numel() for p in active),frozen_motor_sha256=final_motor,identical_motor=True,
        gradient_first_step=first_grad,candidates=candidates,fit=records(goals,final_logits,fit),validation=records(goals,final_logits,val),
        choice_changed_from_initial=int(((final_logits>0)!=(initial>0)).sum()),row_ids=source['id'].tolist())


def main(args):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    data=sys.stdin.buffer.read();with_np=np.load(io.BytesIO(data));source={k:with_np[k] for k in with_np.files}
    raw=args.parent.read_bytes();parent=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    assert parent['mode']=='fixed' if args.own is None else parent['mode']==args.own
    with tarfile.open(mode='w|',fileobj=sys.stdout.buffer) as tar:
        for mode in (('direct','turn') if args.own is None else (args.own,)):
            ck,last,meta=train(source,parent,mode,args.device,center=args.own is None)
            meta.update(source=bytes_sha(data),parent_sha256=bytes_sha(raw),protocol=args.protocol,source_manifest=args.source_sha,seed=11,
                        implementation=bytes_sha(Path(__file__).read_bytes()),actor_implementation=bytes_sha(Path(sys.modules['model'].__file__).read_bytes()))
            for ext,val in (('pt',ck),('json',(json.dumps(meta,indent=2)+'\n').encode()),('final100.pt',last)):
                tag=('reward_fixed_' if args.own is None else 'reward_own_')+mode+'_11'
                i=tarfile.TarInfo(tag+'.'+ext);i.size=len(val);tar.addfile(i,io.BytesIO(val))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--source-sha',required=True);p.add_argument('--protocol',required=True);p.add_argument('--device',default='cpu');p.add_argument('--own',choices=['turn','direct']);main(p.parse_args())
