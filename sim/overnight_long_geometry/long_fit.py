"""Train real long-task motors, then give every timing rule the same warm policy."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from actor import AttentionActor, Config
from data import Bank
from fit import objectives
from long_design import BASE, FOLDS, SEEDS, register, seal, sha
from strong import main as adapt


@torch.inference_mode()
def validate(net,bank):
    net.eval();windows=bank.held("validation",stride=21)
    ids=bank.fields["task"][windows];result={}
    for name,sel in (("long",ids<10),("familiar",ids>=10)):
        part=windows[sel];total=0.
        assert len(part)>0
        for t in part.split(64):
            val=objectives(net,bank.batch(t,12,20),False)[1]
            total+=len(t)*float(val)
        result[name]=total/len(part)
    result["equal_group_mean"]=(result["long"]+result["familiar"])/2
    return result


def warm(p,seed):
    old=BASE/"models"/f"bidi_{seed}.pt";oldref=json.loads(old.with_suffix(".json").read_text())
    assert sha(old)==oldref["weights"]
    target=p/"strong_source"/old.name;receipt=target.with_suffix(".json")
    if receipt.exists():
        assert sha(target)==json.loads(receipt.read_text())["weights"]
        return
    if p.name=="reference":
        if not target.exists():target.symlink_to(old)
        seal(receipt,dict(weights=sha(old),initial=sha(old),extra_steps=0))
        return
    bank=Bank(p,("train","validation"))
    t=torch.arange(*bank.ranges["train"],device="cuda")
    task=bank.fields["task"][t]
    long=t[task<10];short=t[task>=10]
    ck=torch.load(old,map_location="cpu",weights_only=True);net=AttentionActor(Config(**ck["config"])).cuda()
    net.load_state_dict(ck["state"])
    gen=torch.Generator(device="cuda").manual_seed(seed+530)
    torch.manual_seed(seed+871)
    opt=torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.0003)
    best=float("inf");history=[];digest=hashlib.sha256();start=time.monotonic()
    dest=target.with_suffix(".part")
    for step in range(1,8001):
        if step==4801:
            for group in opt.param_groups:group["lr"]=.000075
        net.train()
        a=long[torch.randint(len(long),(32,),generator=gen,device="cuda")]
        b=short[torch.randint(len(short),(32,),generator=gen,device="cuda")]
        window=torch.cat([a,b]);digest.update(window.cpu().numpy().tobytes())
        loss=objectives(net,bank.batch(window,12,20),True)[0]
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True);opt.step()
        if step%2000==0:
            ev=validate(net,bank);ev["step"]=step;history.append(ev)
            print(p.name,seed,step,ev,round(time.monotonic()-start),flush=True)
            if ev["equal_group_mean"]<best:
                best=ev["equal_group_mean"]
                torch.save(dict(config=ck["config"],state=net.state_dict()),dest);dest.replace(target)
    seal(receipt,dict(weights=sha(target),initial=sha(old),extra_steps=8000,seed=seed,history=history,
        selection=min(history,key=lambda v:v["equal_group_mean"]),sample_schedule=digest.hexdigest(),split=sha(p/"data/multichunk/cache/manifest.json")))


def run(root):
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.26)
    torch.set_float32_matmul_precision("high")
    register(root)
    for name in ("reference",*FOLDS):
        for seed in SEEDS:
            p=root/name
            warm(p,seed)
            torch.cuda.empty_cache()
            spec=json.loads((p/"strong_protocol.json").read_text());spec["seeds"]=[seed]
            adapt(p,spec,complete=False)
            torch.cuda.empty_cache()
        (p/"strong_fit.complete").write_text("All registered motors frozen\n")
    (root/"fit.complete").write_text("Complementary long-task policies frozen\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))

