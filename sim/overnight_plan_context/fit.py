"""Fit ordered policies from matched prospective, episode-aligned action windows."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from context import ContextActor, source_forward
from data import Bank
from joint import CANDIDATES, JointActor, distribution, ordered_cost
from plan_register import ARMS, SEEDS, sha, save

def aligned(bank,split):
    lo,hi=bank.ranges[split];t=torch.arange(lo,hi,device="cuda");d=bank.fields
    return t[((t-d['begin'][t])%12==0)&(t+11<=d['end'][t])]

def loss_parts(model,bank,t):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        plans,target,logits,bend,_,pred_loss,residual,independent=source_forward(model,bank,t)
    costs=ordered_cost(plans.float(),target.float());w=distribution(logits,model.method)
    return (w*costs).sum(-1),costs,w,pred_loss,bend,residual,independent

@torch.no_grad()
def validation(model,bank,t):
    model.eval();tot=0.;weight=[];costs=[];errs=[];align=[]
    for b in t.split(24):
        expected,cs,w,pred,bend,residual,independent=loss_parts(model,bank,b)
        tot+=float(expected.sum());weight.append(w.cpu());costs.append(cs.cpu())
        errs.append(float(pred)*len(b));align.append(float((independent-residual).mean())*len(b))
    w=torch.cat(weight);cs=torch.cat(costs)
    return dict(loss=tot/len(t),windows=len(t),duration=w.mean(0).tolist(),
                fixed6=float(cs[:,2].mean()),menu_oracle=float(cs.min(1).values.mean()),
                expected_turn_error=sum(errs)/len(t),alignment_distance=sum(align)/len(t))

def base(root,seed,rule,visible):
    path=root.parent/"models"/f"fixed_{seed}.pt"
    lock=json.loads((root.parent/"locks"/f"fixed_{seed}.json").read_text())
    assert sha(path)==lock['weight']
    ck=torch.load(path,map_location="cpu",weights_only=True)
    torch.manual_seed(seed+309)
    net=ContextActor(rule,visible).cuda()
    state=net.load_state_dict(ck['state'],strict=False)
    assert not state.unexpected_keys and all(k.startswith(("command_","slot","query_plan","plan_goal","age_readout","plan_norm","to_path","expected_")) for k in state.missing_keys)
    return net,ck

@torch.no_grad()
def deployment_checks(model,bank,anchors,ck):
    """Check exact initialized motor, held-plan suffix masking and future invariance."""
    old=JointActor("fixed").cuda().eval();old.load_state_dict(ck["state"])
    model.eval();d=bank.fields;t=anchors[:8];ss=t+4
    ix=(ss[:,None]+torch.arange(-7,1,device=t.device)).maximum(d['begin'][ss,None])
    tick=ix-d['begin'][ss,None];prev=d['action'][(ix-1).clamp_min(0)]*(tick>0)[...,None]
    x=(d['visual'][ix].float(),d['pose'][ix],prev,tick,bank.language[d['task'][ss]])
    plan=torch.randn(len(t),10,7,device=t.device);block=t-d['begin'][t]
    active=torch.ones_like(t,dtype=torch.bool)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        baseline=old.native(old.plan(old.observe(*x)[0])[0].float())
        mem,_=model.observe_plan(x,plan,block,active);out=model.native(model.motor(mem))
        observed=x[:-1];full=(*observed,x[-1])
        past=tuple(v[:,:-1] for v in observed)+(x[-1],)
        earlier,_=model.observe_plan(past,plan,block,active)
        alternate=tuple(v.clone() for v in full)
        alternate[0][:,-1].add_(100)
        altpast=tuple(v[:,:-1] for v in alternate[:-1])+(alternate[-1],)
        changed,_=model.observe_plan(altpast,plan,block,active)
    assert torch.equal(baseline,out) and torch.equal(earlier,changed)
    return dict(base_commands_exact=True,expected_prefix_invariant_to_current_image=True,
                registered_histories=len(t),profile="original eight-padded ACT camera; native round and binary gripper")

@torch.no_grad()
def after_checks(model,bank,t):
    d=bank.fields;ss=t[:16]+6;ix=ss[:,None]+torch.arange(-7,1,device=ss.device)
    ix=ix.maximum(d['begin'][ss,None]);ticks=ix-d['begin'][ss,None]
    prev=d['action'][(ix-1).clamp_min(0)]*(ticks>0)[...,None]
    x=(d['visual'][ix].float(),d['pose'][ix],prev,ticks,bank.language[d['task'][ss]])
    gen=torch.Generator(device="cuda").manual_seed(451)
    plan=torch.randn(len(ss),10,7,generator=gen,device="cuda")
    active=torch.ones_like(ss,dtype=torch.bool);block=ticks[:,-1]-6;blind=plan.clone();blind[:,:6]+=2
    other=plan.clone();other[:,6:]*=-1
    model.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        def inspect(p, full=x):
            pre=tuple(v[:,:-1] for v in full[:-1])+(full[-1],)
            m,z=model.observe_plan(full,p,block,active);prior,_=model.observe_plan(pre,p,block,active)
            return m,z,model.decision(m,z,prior)
        m,z,res=inspect(plan);c,zc,_=inspect(blind)
        diff=(z-zc).abs().max().item()
        # Full current-path conditioning deliberately hides consumed slots. At the prior
        # expectation a command from the previous tick was still available.
        assert diff==0
        _,zz,other_res=inspect(other)
        change=float((z-zz).float().square().mean().sqrt())
        if not model.visible:assert change==0
        alt=tuple(v.clone() for v in x);alt[0][:,-1]+=2
        _,_,revised=inspect(plan,alt)
        assert torch.equal(res[-1],revised[-1])
    return dict(consumed_slots_path_max_abs=diff,unexecuted_suffix_path_rms=change,
                unexecuted_suffix_hazard_mean_abs=float((res[0]-other_res[0]).abs().mean()),
                expected_turn_uses_no_current_frame=True,learned_norm=float(model.to_path.weight.norm()))

def fit(root):
    spec=json.loads((root/"protocol.json").read_text())
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    bank=Bank(root,("train","validation"));tr=aligned(bank,"train");val=aligned(bank,"validation")
    save(root/"source/windows.json",dict(train_windows=len(tr),val_windows=len(val),episodes={k:len(v) for k,v in bank.episodes.items()},
         train_task_ids=sorted(set(v[1] for v in bank.episodes['train'])),val_task_ids=sorted(set(v[1] for v in bank.episodes['validation'])),
         train_index_sha=hashlib.sha256(tr.cpu().numpy().tobytes()).hexdigest(),val_index_sha=hashlib.sha256(val.cpu().numpy().tobytes()).hexdigest()))
    for seed in SEEDS:
        for arm,(rule,visible) in ARMS.items():
            tag=f"{arm}_{seed}";pt=root/"models"/(tag+".pt");lock=root/"locks"/(tag+".json")
            if lock.exists():assert sha(pt)==json.loads(lock.read_text())['weight'];continue
            model,ck=base(root,seed,rule,visible);initial=deployment_checks(model,bank,val,ck)
            torch.manual_seed(seed+701);gen=torch.Generator(device="cuda").manual_seed(seed+701)
            opt=torch.optim.AdamW(model.parameters(),lr=.000075,weight_decay=.008,fused=True)
            ids=hashlib.sha256();best=float("inf");hist=[];proof={}
            for i in range(1,spec["steps"]+1):
                model.train();t=tr[torch.randint(len(tr),(spec["batch"],),device="cuda",generator=gen)]
                ids.update(t.cpu().numpy().tobytes())
                for group in opt.param_groups:group["lr"]=.000075*min(1,i/90)*(1-.65*i/spec["steps"])
                expected,cost,_,pred,*_=loss_parts(model,bank,t)
                loss=expected.mean()+.18*cost.mean()+.05*pred
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                if i==120:
                    proof={name:float(p.grad.norm()) if p.grad is not None else 0. for name,p in model.named_parameters() if name in ("expand.weight","to_path.weight","expected_direction.weight","command_value.weight","action.weight","cut_gain","boundary.0.weight")}
                opt.step()
                if i in spec["checks"]:
                    metrics=validation(model,bank,val);metrics["step"]=i;hist.append(metrics)
                    print(tag,i,round(metrics['loss'],5),flush=True)
                    if metrics['loss']<best:
                        best=metrics['loss'];tmp=pt.with_suffix('.part')
                        torch.save(dict(state=model.state_dict(),rule=rule,visible=visible,selected=metrics),tmp);tmp.replace(pt)
            model.load_state_dict(torch.load(pt,map_location='cuda',weights_only=True)['state'])
            save(lock,dict(weight=sha(pt),protocol=sha(root/'protocol.json'),base_weight=spec['shared'][f'models/fixed_{seed}.pt'],
                           batch_schedule=ids.hexdigest(),validation=hist,initial=initial,gradient=proof,
                           intervention=after_checks(model,bank,val)))
            del model,ck,opt
    save(root/"fit.complete.json",dict(protocol=sha(root/"protocol.json"),weights={p.name:sha(p) for p in sorted((root/"models").glob("*.pt"))}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);fit(p.parse_args().root)

