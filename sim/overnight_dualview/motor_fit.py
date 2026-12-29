"""Train a matched ACT on two synchronized source views or an exterior-camera duplicate."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from actor import Config
from data import Bank
from fit import initialization, objectives, evaluate
from motor_design import ARMS,SEEDS,VIEWS,protocol,sha,write


def merge(front, wrist, view):
    front=front.reshape(len(front),17,32)
    wrist=wrist.reshape(len(wrist),17,32)
    assert front.dtype==wrist.dtype==np.float16 and len(front)==len(wrist)
    return np.concatenate((front,wrist if view=="dual" else front),axis=-1).reshape(len(front),1088)


class ViewBank(Bank):
    def __init__(self,root,arm,view):
        self.root=root
        self.design=json.loads((root/"source/design.json").read_text())["splits"]
        fields={k:[] for k in ("visual","pose","action","begin","end","task")}
        self.ranges={};self.episodes={};self.hashes={};n=0
        for split in ("train","validation"):
            first=n;self.episodes[split]=[]
            inputs=hashlib.sha256();targets=hashlib.sha256()
            for row in self.design[split]:
                with np.load(root/"source/data"/arm/"episodes"/row["file"]) as f:
                    q,a=f["q"].astype("f"),f["a"].astype("f")
                    if "front" in f and "wrist" in f:
                        z=merge(f["front"],f["wrist"],view)
                    else:
                        z=f["v1c_"+view].reshape(len(q),1088)
                    assert z.dtype==np.float16 and np.isfinite(z).all()
                    assert q.shape==(len(z),8) and a.shape==(len(z),7) and np.isin(a[:,6],(-1.,1.)).all()
                    if view=="repeat":
                        regions=z.reshape(len(q),17,64)
                        assert np.array_equal(regions[:,:,:32],regions[:,:,32:])
                identity=(row["file"]+"|"+str(row["id"])+"|"+str(row["task"])+"\n").encode()
                inputs.update(identity);inputs.update(z.tobytes())
                targets.update(identity);targets.update(q.tobytes());targets.update(a.tobytes())
                size=len(a)
                for key,value in (("visual",z),("pose",q),("action",a),("begin",np.full(size,n,"i8")),
                                  ("end",np.full(size,n+size-1,"i8")),("task",np.full(size,row["task"],"i8"))):
                    fields[key].append(value)
                self.episodes[split].append((row["id"],row["task"],n,size));n+=size
            self.ranges[split]=(first,n);self.hashes[split]=dict(visual=inputs.hexdigest(),target=targets.hexdigest(),ticks=n-first,episodes=len(self.episodes[split]))
        assert self.hashes["train"]["ticks"]==154558 and self.hashes["validation"]["ticks"]==17438
        self.fields={key:torch.from_numpy(np.concatenate(values)).cuda()for key,values in fields.items()}
        with np.load(root/"inputs/text_clip.npz") as f:
            lang=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
        self.language=torch.as_tensor(lang,device="cuda",dtype=torch.float32)
        self.steps=torch.arange(-64,65,device="cuda")


def train(root,arm,view,seed):
    plan=protocol(root);osrc=root/"outputs"/arm
    tag=f"{view}_{seed}";weight=osrc/"models"/(tag+".pt");weight.parent.mkdir(parents=True,exist_ok=True)
    receipt=weight.with_suffix(".json")
    if receipt.exists():
        assert json.loads(receipt.read_text())["weights"]==sha(weight)
        return
    torch.set_float32_matmul_precision("high")
    dataset=ViewBank(root,arm,view)
    source=osrc/f"source_{view}.json"
    write(source,dict(protocol=sha(root/"motor_protocol.json"),arm=arm,view=view,source=dataset.hashes),True)
    model=initialization(Config("causal",cells=64,scene=64),seed)
    dataset.normalize(model)
    init=hashlib.sha256()
    for p in model.parameters():init.update(p.detach().float().cpu().numpy().tobytes())
    torch.cuda.manual_seed(seed+917)
    rng=torch.Generator(device="cuda").manual_seed(seed+383)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.0003)
    schedule=hashlib.sha256();first,last=dataset.ranges["train"]
    started=time.monotonic();best=float("inf");scores={};chosen=None
    for step in range(1,plan["steps"]+1):
        if step==12001:
            for group in opt.param_groups:group["lr"]=.00018
        model.train()
        idx=torch.randint(first,last,(plan["batch"],),generator=rng,device="cuda")
        schedule.update(idx.cpu().numpy().tobytes())
        loss,err,_,_=objectives(model,dataset.batch(idx,12,20),True)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        if step%1000==0:print(arm,tag,step,float(err.detach()),round(time.monotonic()-started,1),flush=True)
        if step in plan["checkpoints"]:
            result=evaluate(model,dataset,"validation");scores[str(step)]=result
            if result["action_l1"]<best:
                best=result["action_l1"];chosen=step;tmp=weight.with_suffix(".part")
                torch.save(dict(config=vars(model.cfg),state=model.state_dict()),tmp);tmp.replace(weight)
    assert chosen is not None
    record=dict(arm=arm,view=view,seed=seed,weights=sha(weight),protocol=sha(root/"motor_protocol.json"),source=sha(source),
                split_targets={k:v["target"]for k,v in dataset.hashes.items()},initial_parameters=init.hexdigest(),
                schedule=schedule.hexdigest(),steps=plan["steps"],parameters=sum(p.numel()for p in model.parameters()),
                selected=chosen,validation=scores,seconds=time.monotonic()-started)
    peer=osrc/"models"/f"{'dual' if view=='repeat' else 'repeat'}_{seed}.json"
    if peer.exists():
        other=json.loads(peer.read_text())
        for k in ("initial_parameters","schedule","split_targets","steps","parameters","protocol"):assert other[k]==record[k],k
    write(receipt,record,True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm",choices=ARMS)
    p.add_argument("view",choices=VIEWS);p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args();train(a.root,a.arm,a.view,a.seed)
