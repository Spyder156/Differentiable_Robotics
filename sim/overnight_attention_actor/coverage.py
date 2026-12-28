"""Counterbalance five-demonstration coverage within each formerly untrained instruction."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,time
import numpy as np
import torch
from native import atomic_json,read_actor
from data import Bank
from fit import evaluate,objectives
from register import sha
from vector import run as native_run


def register(root):
    study=root/"coverage";study.mkdir(exist_ok=True)
    for sub in ("models","native","locks","logs","source"):(study/sub).mkdir(exist_ok=True)
    for name in ("code","inputs"):
        p=study/name
        if not p.exists():p.symlink_to(root/name,target_is_directory=True)
    base=json.loads((root/"data/multichunk/cache/manifest.json").read_text())["splits"]
    design={};source=set(r["id"]for r in base["train"]);valid=set(r["id"]for r in base["validation"])
    assert source.isdisjoint(valid)
    for task in range(10):
        pool=[r for r in base["unseen"]if r["task"]==task]
        rank=lambda r:hashlib.sha256(("five-demo-source-coverage-v1|"+r["file"]).encode()).hexdigest()
        chosen=sorted(pool,key=rank)[:5];assert len(chosen)==5;design[str(task)]=chosen
        assert all(r["id"]not in source|valid for r in chosen)
    cases=[dict(suite="10",task=k,init=i,exposure="long")for k in range(10)for i in (5,35)]
    cases += [dict(suite=s,task=k,init=5,exposure="familiar")for s in ("spatial","object","goal")for k in (0,4)]
    spec=dict(seeds=[11,22,33],modes=["no_extra","even","odd"],cases=cases,selected=design,source_seed_rule="SHA256 of the literal five-demo-source-coverage-v1| plus source filename; select five lowest hashes per long-task ID. The rule only reads original demonstration identifiers. No native test outcome, performance rank, trajectory content, image, or initialization filename enters selection.",updates=4000,batch_original=48,batch_support=32,
              method="Fine-tune the exact frozen source-only causal ACT parent over 4,000 updates, identical optimizer and samples for 48 original source windows. The other 32 windows draw uniformly across 5 covered long instructions, then uniformly across that instruction's five selected demos, then uniformly in fractional episode time. Even/odd compete with exactly 25 support trajectories each, with the same random uniforms, optimizer, zero deployment latent and action budget. Keep parent source normalization and fixed final checkpoint. The other 354 long demonstrations are not loaded by either fit (and each fit loads only its own 25).",
              counterfactual="For every long instruction, score the actor trained with five examples for THIS instruction against the actor trained with the same number of OTHER long-instruction demos. Include the original parent on every initial state. The six familiar physical starts assess retention. Native positives here are few-shot exposure, distinct from the primary zero-shot LIBERO-10 panel.",
              selection="Fixed 4,000 updates and no native or long-demo validation selection. Source-only original 131 validation demonstration episodes measured for reporting. Source support windows are allowed to end near trajectory boundaries; invalid future controls masked by the unchanged ACT objective.",
              source_manifest=sha(root/"data/multichunk/cache/manifest.json"),code=sha(Path(__file__)))
    p=study/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==spec
    else:atomic_json(p,spec)
    for name,parity in (("even",0),("odd",1)):
        overlay=study/"source"/name;(overlay/"data/multichunk/cache").mkdir(parents=True,exist_ok=True)
        for p,target in ((overlay/"data/encoder_v1c",root/"data/encoder_v1c"),(overlay/"inputs",root/"inputs")):
            if not p.is_symlink():p.symlink_to(target,target_is_directory=True)
        selected=[r for k in range(parity,10,2)for r in design[str(k)]]
        m=overlay/"data/multichunk/cache/manifest.json";val={"splits":{"source":base["train"],"support":selected,"validation":base["validation"]}}
        if m.exists():assert json.loads(m.read_text())==val
        else:atomic_json(m,val)
    return study,spec


def fit(root,seed,fold):
    study,spec=register(root);parent=root/"models"/f"causal_{seed}.pt";out=study/"models"/f"{fold}_{seed}.pt"
    rec=out.with_suffix(".json")
    if rec.exists():return
    overlay=study/"source"/fold;b=Bank(overlay,("source","support","validation"));net=read_actor(parent)
    episodes=b.episodes["support"];assert len(episodes)==25
    begin=torch.tensor([x[2]for x in episodes],device="cuda");size=torch.tensor([x[3]for x in episodes],device="cuda")
    g=torch.Generator(device="cuda").manual_seed(seed+765);torch.cuda.manual_seed(seed+112);torch.set_float32_matmul_precision("high")
    opt=torch.optim.AdamW(net.parameters(),lr=.00009,weight_decay=.0003)
    step_hash=hashlib.sha256();start=time.monotonic()
    for j in range(1,spec["updates"]+1):
        original=torch.randint(*b.ranges["source"],(spec["batch_original"],),generator=g,device="cuda")
        e=torch.randint(25,(spec["batch_support"],),generator=g,device="cuda");unit=torch.rand(len(e),generator=g,device="cuda");support=begin[e]+(unit*size[e]).long()
        if j%100==0:
            for x in (original,e,unit):step_hash.update(x.cpu().numpy().tobytes())
        net.train();loss,cmd,_,_=objectives(net,b.batch(torch.cat([original,support]),12,20),True)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if j%1000==0:print(fold,seed,j,float(cmd.detach()),flush=True)
    evaluation=evaluate(net,b,"validation");tmp=out.with_suffix(".part");torch.save(dict(config=vars(net.cfg),state=net.state_dict()),tmp);tmp.replace(out)
    atomic_json(rec,dict(weights=sha(out),parent=sha(parent),protocol=sha(study/"protocol.json"),source_files=sha(overlay/"data/multichunk/cache/manifest.json"),seed=seed,fold=fold,updates=spec["updates"],source_validation=evaluation,
          sample_schedule=step_hash.hexdigest(),support_ids=[x[0]for x in episodes],support_frames=sum(x[3]for x in episodes),seconds=time.monotonic()-start))


def deploy(root,seed,width):
    study,spec=register(root);base=root/"models"/f"causal_{seed}.pt"
    guard=(root/"secondary_native.mutex").open("a");fcntl.flock(guard,fcntl.LOCK_EX)
    raw=study/"models"/f"no_extra_{seed}.pt"
    if not raw.is_symlink():raw.symlink_to(base)
    receipts=[json.loads((study/"models"/f"{k}_{seed}.json").read_text())for k in ("even","odd")]
    assert all(r["parent"]==sha(base) and r["protocol"]==sha(study/"protocol.json")for r in receipts)
    assert len({r["sample_schedule"]for r in receipts})==1 and set(receipts[0]["support_ids"]).isdisjoint(receipts[1]["support_ids"])
    phase=f"s{seed}";lock=study/"locks"/(phase+".json");weights={f"{k}_{seed}":sha(study/"models"/f"{k}_{seed}.pt")for k in spec["modes"]}
    val=dict(weights=weights,seed=seed,protocol=sha(study/"protocol.json"),camera=sha(root/"camera_parity.json"),code={f:sha(root/"code"/f)for f in ("actor.py","native.py","data.py","vector.py","coverage.py")},shared_source_batch=receipts[0]["sample_schedule"],parent=sha(base))
    if lock.exists():assert json.loads(lock.read_text())==val
    else:atomic_json(lock,val)
    native_run(study,phase,width,22660)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","fit","native"));p.add_argument("root",type=Path);p.add_argument("--seed",type=int);p.add_argument("--fold",choices=("even","odd"));p.add_argument("--width",type=int,default=5);a=p.parse_args();register(a.root)
    if a.command=="fit":fit(a.root,a.seed,a.fold)
    if a.command=="native":deploy(a.root,a.seed,a.width)
