"""Fit matched native action motors on the two newly fitted camera representations."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from actor import Config
from compare import RegionalBank
from fit import evaluate,initialization,objectives
from design import ARMS,SEEDS,atomic,register,sha,shared_input


def fit(root,arm,seed):
    plan=register(root);base=root/arm;source=shared_input(root,arm)
    (base/"models").mkdir(exist_ok=True)
    path=base/"models"/f"{arm}_{seed}.pt";receipt=path.with_suffix(".json")
    if receipt.exists():
        record=json.loads(receipt.read_text());assert record["weights"]==sha(path) and record["protocol"]==sha(root/"motor_protocol.json")
        return
    torch.set_float32_matmul_precision("high")
    bank=RegionalBank(base,"v1c");model=initialization(Config("causal",cells=32,scene=32),seed);bank.normalize(model)
    initial=hashlib.sha256()
    for parameter in model.parameters():initial.update(parameter.detach().float().cpu().numpy().tobytes())
    torch.cuda.manual_seed(seed+917);generator=torch.Generator(device="cuda").manual_seed(seed+383)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.0003)
    scores={};best=float("inf");selected=None;schedule=hashlib.sha256();sampled=hashlib.sha256()
    started=time.monotonic();lo,hi=bank.ranges["train"]
    for step in range(1,plan["steps"]+1):
        if step==12001:
            for group in optimizer.param_groups:group["lr"]=.00018
        model.train();idx=torch.randint(lo,hi,(plan["batch"],),generator=generator,device="cuda")
        ids=idx.cpu().numpy().tobytes();schedule.update(ids)
        if step<=3 or step%500==0:sampled.update(ids)
        loss,err,_,_=objectives(model,bank.batch(idx,12,20),True)
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
        if step%1000==0: print(arm,seed,step,float(err.detach()),round(time.monotonic()-started,1),flush=True)
        if step in plan["validate"]:
            result=evaluate(model,bank,"validation");scores[str(step)]=result
            if result["action_l1"]<best:
                best=result["action_l1"];selected=step;temp=path.with_suffix(".part")
                torch.save(dict(config=vars(model.cfg),state=model.state_dict()),temp);temp.replace(path)
    assert selected is not None
    data=dict(arm=arm,seed=seed,weights=sha(path),initial_parameters=initial.hexdigest(),full_training_schedule=schedule.hexdigest(),original_batch_schedule=sampled.hexdigest(),source=sha(base/"motor_source.json"),source_labels=source["source"]["train"]["ordered_labels"],params=sum(p.numel()for p in model.parameters()),steps=plan["steps"],selected=selected,source_validation=scores,seconds=time.monotonic()-started,protocol=sha(root/"motor_protocol.json"))
    other=next(a for a in ARMS if a!=arm);peer=root/other/"models"/f"{other}_{seed}.json"
    if peer.exists():
        peer_data=json.loads(peer.read_text())
        for k in ("initial_parameters","full_training_schedule","params","steps","source_labels","protocol"):assert peer_data[k]==data[k],k
    atomic(receipt,data)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm",choices=ARMS);p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args();fit(a.root,a.arm,a.seed)
