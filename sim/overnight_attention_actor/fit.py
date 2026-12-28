"""Fit the frozen-vision ACT family with the same ordered demonstrations and future-label cutoff."""
from pathlib import Path
import argparse,copy,hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
from actor import AttentionActor,Config
from data import Bank
from register import sha,VARIANTS


def initialization(cfg,seed):
    torch.manual_seed(seed);reference=AttentionActor(Config("causal",history=cfg.history)).state_dict()
    torch.manual_seed(seed);model=AttentionActor(cfg)
    common={k:v for k,v in reference.items() if k in model.state_dict() and model.state_dict()[k].shape==v.shape}
    model.load_state_dict(common,strict=False)
    return model.cuda()


def objectives(model,batch,training):
    obs,a,qfuture,valid,zfuture,eligible=batch;z,q,prev,tick,lang=obs
    target=(a-model.am)/model.astd
    with torch.autocast("cuda",dtype=torch.bfloat16):
        memory=model.mix(*obs)
        pred,pose,kl=model.plan(memory,target if training else None,valid)
        aux=model.predict_change(memory,a) if model.cfg.aux!="none" else None
    err=(pred.float()-target).abs().mean(-1)
    forward=(pose.float()-(qfuture-q[:,-1:])/model.qs).abs().mean(-1)
    command=(err*valid).sum()/valid.sum()
    loss=((err+.12*forward)*valid).sum()/valid.sum()+.025*kl
    auxerr=command.detach()*0.
    if aux is not None:
        change=(zfuture-z[:,-1:])/model.vs
        penalty=F.smooth_l1_loss(aux.float(),change,reduction="none")
        parts=.5*penalty[:,:,:model.cfg.scene].mean(-1)+.5*penalty[:,:,model.cfg.scene:].mean(-1)
        auxerr=(parts*eligible).sum()/eligible.sum().clamp_min(1);loss=loss+.18*auxerr
    return loss,command,auxerr,pred


@torch.no_grad()
def evaluate(model,bank,part):
    model.eval();total=weight=0.;aux=0.
    for t in bank.held(part).split(96):
        _,c,f,_=objectives(model,bank.batch(t,model.cfg.history,model.cfg.horizon),False)
        total+=len(t)*float(c);aux+=len(t)*float(f);weight+=len(t)
    return dict(action_l1=total/weight,future_loss=aux/weight,windows=weight)


def fit(root,bank,variant,seed,pilot=0):
    spec=json.loads((root/"protocol.json").read_text())
    assert all(sha(root/"code"/f)==h for f,h in spec["code"].items())
    output=root/"models"/f"{variant}_{seed}.pt";receipt=output.with_suffix(".json")
    if receipt.exists()and not pilot:return
    kind,aux=VARIANTS[variant];cfg=Config(kind,aux=aux,history=spec["history"])
    net=initialization(cfg,seed);bank.normalize(net)
    torch.cuda.manual_seed(seed+917)
    gen=torch.Generator(device="cuda").manual_seed(seed+383);optimizer=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0003)
    best=float("inf");scores={};start=time.monotonic();steps=pilot or spec["steps"];first,last=bank.ranges["train"]
    batch_digest=hashlib.sha256()
    for step in range(1,steps+1):
        if step==12001:
            for group in optimizer.param_groups:group["lr"]=.00018
        net.train();t=torch.randint(first,last,(spec["batch"],),generator=gen,device="cuda")
        if step<=3 or step%500==0:batch_digest.update(t.cpu().numpy().tobytes())
        loss,cmd,forecast,_=objectives(net,bank.batch(t,cfg.history,cfg.horizon),True)
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);optimizer.step()
        if step%500==0 or step==steps:print(variant,seed,step,round(float(cmd),5),round(float(forecast),5),round(time.monotonic()-start,2),flush=True)
        if not pilot and step in spec["validate"]:
            result=evaluate(net,bank,"validation");scores[str(step)]=result
            if result["action_l1"]<best:
                best=result["action_l1"];chosen=step;tmp=output.with_suffix(".part")
                torch.save(dict(config=vars(cfg),state=net.state_dict()),tmp);tmp.replace(output)
    if pilot:return
    net.load_state_dict(torch.load(output,weights_only=True)["state"])
    data=dict(seed=seed,variant=variant,steps=steps,examples=steps*spec["batch"],chosen=chosen,validation=scores,
              batch_schedule=batch_digest.hexdigest(),weights=sha(output),protocol=sha(root/"protocol.json"),source_manifest=sha(root/"data/multichunk/cache/manifest.json"),
              params=sum(p.numel()for p in net.parameters()),mixed_width=net.cfg.width,seconds=time.monotonic()-start)
    tmp=receipt.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(receipt)


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--pilot",type=int,default=0);p.add_argument("--modes",nargs="+",default=list(VARIANTS));p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33]);args=p.parse_args()
    torch.set_float32_matmul_precision("high");bank=Bank(args.root,("train","validation"))
    for seed in args.seeds:
        for variant in args.modes:fit(args.root,bank,variant,seed,args.pilot)
if __name__=="__main__":main()
