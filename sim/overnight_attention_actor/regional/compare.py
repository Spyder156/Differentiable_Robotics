"""Exactly matched ACT training from raw DINO, causal filtered DINO and original INERTIA."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import torch
from actor import AttentionActor,Config
from fit import initialization,objectives,evaluate
from data import Bank
from native import atomic_json
from register import sha

MODES=("raw","ema","v1c")
ALPHA=.25


def protocol(root):
    spec=dict(modes=list(MODES),seeds=[11,22,33],updates=18000,checkpoint_steps=[4500,9000,13500,18000],batch=80,history=12,horizon=20,execute=10,
          cases=[dict(suite=s,task=k,init=i,exposure="unseen"if s=="10"else"familiar")for s in ("spatial","object","goal","10")for k in range(10)for i in (12,37)],
          question="Change only the frozen visual input to an identical causal attention ACT. Primary comparisons: original INERTIA minus raw DINO; causal EMA-DINO minus raw DINO; INERTIA minus EMA-DINO. Measure complete task success and held named-target acquisition within the same physical starts, fit seeds, instruction and motor cadence.",
          encoder="17 spatially indexed 32-dimensional source-whitened PCA cells in every condition. Raw: original DINOv2-base global CLS and 4x4 pooled raw patch cells. v1c: original INERTIA learned global head and 4x4 learned regional heads. EMA: arithmetic 0.25 current raw cell + 0.75 preceding EMA, seeded by the very first actual measurement of each individual episode, full-precision state, FP16 encoded sample. No future image or action. Both cameras receive identically resized exterior RGB and identical sensor+instruction context.",
          fit="Same seeded ACT initialization, training/validation split, times sampled, 18k updates, validation choices, action posterior/decoder, 20 ordered control labels, .12 future-proprioception loss, .025 KL regularizer, shared source-only fitting/normalization. Scale per-input coordinates by each representation's train-only mean and variance. Motor sees six pose and two finger coordinates, previous actual native 7-action, task instruction, chronological tick. Validate native camera against exact source frames before accessing native test outcomes.",
          claims="Strictly a dimensionality-matched compact input experiment. Comparing with the separate 2304-D main study changes both active visual bandwidth and initial state roster. Encoder pretraining history is different. The raw-DINO to native-v1c contrast changes encoder content and cannot by itself attribute effects to temporal smoothness.",
          starting_source_code={k:sha(root/"code"/k)for k in ("actor.py","data.py","fit.py","register.py","compare.py","sensor.py","regional_native.py","native.py","vector.py")},data_design=sha(root/"data/design.json"),projections=sha(root/"data/projections.npz"))
    dest=root/"protocol.json"
    if dest.exists():assert json.loads(dest.read_text())==spec
    else:atomic_json(dest,spec)
    return spec


def filtered(x):
    y=np.empty_like(x);state=x[0].astype("f").copy();y[0]=state
    for i in range(1,len(x)):
        state=ALPHA*x[i].astype("f")+(1-ALPHA)*state;y[i]=state
    return y


class RegionalBank(Bank):
    def __init__(self,root,kind,parts=("train","validation")):
        self.root=root;self.design=json.loads((root/"data/design.json").read_text())["splits"]
        out={k:[]for k in ("visual","pose","action","begin","end","task")};n=0;self.episodes={};self.ranges={}
        for p in parts:
            first=n;episodes=[]
            for row in self.design[p]:
                with np.load(root/"data/episodes"/row["file"])as ep:
                    q,a=ep["q"],ep["a"];z=ep["inertia" if kind=="v1c"else "raw"].reshape(len(q),544).astype("f2")
                    assert q.shape==(len(z),8)and a.shape==(len(z),7)and np.isin(a[:,6],[-1,1]).all()
                    if kind=="ema":z=filtered(z)
                    sz=len(q)
                    for k,v in (("visual",z),("pose",q.astype("f")),("action",a.astype("f")),("begin",np.full(sz,n,"i8")),("end",np.full(sz,n+sz-1,"i8")),("task",np.full(sz,row["task"],"i8"))):out[k].append(v)
                    episodes.append((row["id"],row["task"],n,sz));n+=sz
            self.episodes[p]=episodes;self.ranges[p]=(first,n)
        with np.load(root/"inputs/text_clip.npz")as f:lang=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
        self.language=torch.as_tensor(lang,device="cuda",dtype=torch.float32);self.steps=torch.arange(-64,65,device="cuda")
        self.fields={k:torch.from_numpy(np.concatenate(v)).cuda()for k,v in out.items()}


def fit(root,kind,seed):
    spec=protocol(root);weight=root/"models"/f"{kind}_{seed}.pt";receipt=weight.with_suffix(".json")
    if receipt.exists():return
    cfg=Config("causal",cells=32,scene=32);bank=RegionalBank(root,kind)
    torch.set_float32_matmul_precision("high");net=initialization(cfg,seed);bank.normalize(net)
    initial=hashlib.sha256()
    for p in net.parameters():initial.update(p.detach().float().cpu().numpy().tobytes())
    torch.cuda.manual_seed(seed+917);g=torch.Generator(device="cuda").manual_seed(seed+383)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0003);scores={};best=float("inf");batch_hash=hashlib.sha256();start=time.monotonic();lo,hi=bank.ranges["train"]
    for j in range(1,spec["updates"]+1):
        if j==12001:
            for group in opt.param_groups:group["lr"]=.00018
        net.train();t=torch.randint(lo,hi,(spec["batch"],),generator=g,device="cuda")
        if j<=3 or j%500==0:batch_hash.update(t.cpu().numpy().tobytes())
        loss,cmd,_,_=objectives(net,bank.batch(t,12,20),True)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        if j%1000==0:print(kind,seed,j,float(cmd.detach()),round(time.monotonic()-start,1),flush=True)
        if j in spec["checkpoint_steps"]:
            result=evaluate(net,bank,"validation");scores[j]=result
            if result["action_l1"]<best:
                best=result["action_l1"];chosen=j;tmp=weight.with_suffix(".part");torch.save(dict(config=vars(cfg),state=net.state_dict()),tmp);tmp.replace(weight)
    atomic_json(receipt,dict(mode=kind,seed=seed,weights=sha(weight),initial_parameters=initial.hexdigest(),batch_schedule=batch_hash.hexdigest(),params=sum(p.numel()for p in net.parameters()),steps=spec["updates"],selected=chosen,source_validation=scores,source_ticks=hi-lo,
              validation_ticks=len(bank.fields["visual"])-hi,seconds=time.monotonic()-start,protocol=sha(root/"protocol.json")))
    print("selected",kind,seed,chosen,best,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","fit"));p.add_argument("root",type=Path);p.add_argument("--kind",choices=MODES);p.add_argument("--seed",type=int);a=p.parse_args();protocol(a.root)
    if a.command=="fit":fit(a.root,a.kind,a.seed)
