"""Source-only fitting, independent decision sealing, and paired native evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from attention_motor import Refiner
from mixer import camera_tokens, ReturnMixer

BRANCHES=("extra_pass","refresh")

def digest(file):
    h=hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def write_json(path,data):
    tmp=path.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

def load_sensors(native,split,parent):
    path=native/"forks"/split/"exposed"
    entries=[];all_ids=[];digests={};v=[];s=[];a=[];metadata=[]
    canon=lambda x:" ".join(str(x).lower().replace("_"," ").split())
    lookup={canon(sentence):i for i,sentence in enumerate(parent.sentences)}
    for file in sorted(path.glob("*.npz")):
        with np.load(file,allow_pickle=False) as fields:
            ident=str(fields["id"].item())
            if ident in digests:raise ValueError(f"Repeated native case {ident}")
            digests[ident]=digest(file);all_ids.append(ident)
            if not bool(fields["reached"]):continue
            idx=lookup[canon(fields["instruction"].item())]
            rgb=fields["rgb9"][::2]
            robot=fields["q9"][::2];previous=fields["prev9"][::2]
            if (rgb.shape,robot.shape,previous.shape)!=((5,2,64,64,3),(5,8),(5,7)):raise ValueError(file)
            frame=camera_tokens(parent,torch.from_numpy(rgb)[None],parent.goal_table[idx:idx+1])[0]
            entries.append(ident);v.append(frame);s.append(np.concatenate((robot,previous),axis=-1))
            a.append(np.r_[fields["robot"],fields["held"].flatten()])
            metadata.append(dict(id=ident,group=f"{fields['suite'].item()}:{int(fields['task'])}",layout=int(fields["layout"]),tick=int(fields["tick"])))
    if not entries:raise ValueError(f"No reached rows in {path}")
    return dict(ids=entries,all_ids=all_ids,digests=digests,meta=metadata,
                tensor=(torch.stack(v),torch.tensor(np.stack(s),dtype=torch.float32),torch.tensor(np.stack(a),dtype=torch.float32)))

def get_labels(data,path):
    rows=json.loads(path.read_text())
    if isinstance(rows,dict):rows=rows["rows"]
    by_id={str(r["id"]):r for r in rows}
    if len(by_id)!=len(rows) or set(data["all_ids"])!=set(by_id):raise ValueError(f"Rewards/sensors not aligned in {path}")
    keep=[];labels=[];base=[]
    for i,key in enumerate(data["ids"]):
        r=by_id[key]
        if not r["reached"] or not r["strict"]:continue
        goals=np.asarray([int(r["arms"][k]["goal"]) for k in ("carry",*BRANCHES)])
        if not set(goals.tolist())<={0,1}:raise ValueError(r)
        keep.append(i);labels.append(goals[1:]-goals[0]);base.append(goals[0])
    return np.asarray(keep,int),torch.tensor(np.array(labels),dtype=torch.float32),np.asarray(base)

def forward(net,data,ix):
    return net(*(t[ix] for t in data["tensor"]))

def choose(scores,ids,fraction):
    n=len(scores);k=int(np.floor(n*fraction))
    order=np.lexsort((np.array(ids),-np.asarray(scores)))
    on=np.zeros(n,dtype=bool);on[order[:k]]=True
    return on

def fit_one(parent,datasets,labels,mode,seed,cfg,output):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    train,val=datasets;ti,ty,_=labels[0];vi,vy,_=labels[1]
    net=ReturnMixer(parent,mode.endswith("turn"));net.set_stats(train["tensor"][1][ti],train["tensor"][2][ti])
    trained=mode.startswith("trained")
    mixer=[*net.mix.parameters(),*net.norm.parameters(),*net.sensor.parameters()]
    for p in mixer:p.requires_grad_(trained)
    groups=[dict(params=net.output.parameters(),lr=cfg["head_lr"])]
    if trained:groups.append(dict(params=mixer,lr=cfg["mixer_lr"]))
    opt=torch.optim.AdamW(groups,weight_decay=cfg["weight_decay"])
    path=output/f"{mode}_{seed}.pt";best=float("inf");trace=[];gradient=0
    for step in range(max(cfg["updates"])+1):
        if step in cfg["updates"]:
            with torch.no_grad():mse=float((forward(net,val,vi)-vy).square().mean())
            trace.append([step,mse])
            if mse<best:
                best=mse;picked=step
                torch.save(net.state_dict(),path)
        if step==max(cfg["updates"]):break
        ii=rng.integers(len(ti),size=cfg["batch"])
        loss=(forward(net,train,ti[ii])-ty[ii]).square().mean()
        opt.zero_grad();loss.backward()
        if trained and step==0:gradient=float(net.mix.in_proj_weight.grad.norm())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    net.load_state_dict(torch.load(path,weights_only=True));net.eval()
    with torch.no_grad():
        visual,s,aux=(t[:5] for t in train["tensor"])
        path0=net.path(visual[:,:1].expand_as(visual),s[:,:1].expand_as(s))
        stationary=float((path0[:,1:]-path0[:,:-1]).abs().max())
        changed=visual.clone();changed[:,-1]+=50
        future=float((net.path(visual,s)[:,:2]-net.path(changed,s)[:,:2]).abs().max())
        if max(stationary,future)>1e-6:raise ValueError("Inconsistent causal coordinates")
    return net,dict(selected_step=picked,validation=trace,first_mixer_gradient=gradient,stationary=stationary,future_leak=future,sha256=digest(path))

def run_fit(native,root,parent,protocol):
    partitions=["fit","validation"]
    data=[load_sensors(native,s,parent) for s in partitions]
    labels=[get_labels(d,native/"forks"/s/"rewards.json") for d,s in zip(data,partitions)]
    cfg=protocol["training_budget"];out=root/"fit";out.mkdir(exist_ok=True)
    receipt={};cal={}
    for mode in ("fixed_turn","trained_turn","fixed_state","trained_state"):
        scores=[]
        for seed in cfg["seeds"]:
            net,info=fit_one(parent,data,labels,mode,seed,cfg,out)
            receipt[f"{mode}_{seed}"]=info
            with torch.no_grad():scores.append(forward(net,data[1],labels[1][0]).numpy())
        cal[mode]={str(q):np.quantile(np.mean(scores,0),1-q,axis=0).tolist() for q in (.25,.5)}
    write_json(root/"training.json",dict(models=receipt,thresholds=cal,protocol_sha=digest(root/"protocol.json"),
                    source={s:dict(rows=len(d["ids"]),strict=len(y[0]),changed=(y[1]!=0).sum(0).tolist(),fingerprints=d["digests"]) for s,d,y in zip(partitions,data,labels)}))

def seal(native,root,parent,protocol):
    if (root/"held_lock.json").exists():raise ValueError("Held choices already sealed")
    receipt=json.loads((root/"training.json").read_text())
    data=load_sensors(native,"test",parent)
    if len(data["all_ids"])!=88:raise ValueError("Incomplete registered roster")
    scores={};choices={}
    with torch.no_grad():
        for mode,cal in receipt["thresholds"].items():
            predictions=[]
            for seed in protocol["training_budget"]["seeds"]:
                path=root/"fit"/f"{mode}_{seed}.pt"
                if digest(path)!=receipt["models"][path.stem]["sha256"]:raise ValueError(path)
                net=ReturnMixer(parent,mode.endswith("turn")).eval()
                net.load_state_dict(torch.load(path,weights_only=True))
                predictions.append(net(*data["tensor"]).numpy())
            score=np.mean(predictions,0);scores[mode]=score.tolist()
            for q,thresholds in cal.items():
                choices[f"{mode}_budget{q}"]=np.stack([choose(score[:,i],data["ids"],float(q)) for i in range(2)],1).tolist()
                choices[f"{mode}_online{q}"]=(score>thresholds).tolist()
    tick=np.asarray([m["tick"] for m in data["meta"]])
    # Two outcome-independent controls, evaluated on exactly the same held cases.
    for frac in (.25,.5):
        stable=np.array([int(hashlib.sha256(k.encode()).hexdigest()[:8],16) for k in data["ids"]],dtype=float)
        for mode,x in (("stable",stable),("late",tick)):
            choices[f"{mode}_budget{frac}"]=np.repeat(choose(x,data["ids"],frac)[:,None],2,axis=1).tolist()
    write_json(root/"held_lock.json",dict(ids=data["ids"],all_ids=data["all_ids"],meta=data["meta"],digests=data["digests"],scores=scores,choices=choices,training_sha=digest(root/"training.json")))

def analyze(native,root):
    lock=json.loads((root/"held_lock.json").read_text())
    ix,y,base=get_labels(lock,native/"forks/test/rewards.json");y=y.numpy().astype(int)
    group=np.array([m["group"] for m in lock["meta"]])[ix]
    results={};pairs={}
    for k,c in lock["choices"].items():
        take=np.array(c)[ix];effect=take*y
        results[k]=dict(offers=take.sum(0).tolist(),success=(base[:,None]+effect).sum(0).tolist(),rescues=(effect>0).sum(0).tolist(),losses=(effect<0).sum(0).tolist())
    for q in (.25,.5):
        for a,b in (("trained_turn","trained_state"),("trained_turn","fixed_turn"),("trained_turn","stable"),("trained_state","fixed_state")):
            change=(np.array(lock["choices"][f"{a}_budget{q}"])[ix].astype(int)-np.array(lock["choices"][f"{b}_budget{q}"])[ix].astype(int))*y
            groups=np.unique(group);counts=np.stack([change[group==g].sum(0) for g in groups]);sizes=np.array([(group==g).sum() for g in groups])
            rng=np.random.default_rng(71);draw=rng.integers(len(groups),size=(10000,len(groups)))
            boots=counts[draw].sum(1)/sizes[draw].sum(1)[:,None]
            pairs[f"{a}_vs_{b}_{q}"]=dict(net=change.sum(0).tolist(),interval95=np.quantile(boots,[.025,.975],axis=0).T.tolist())
    write_json(root/"results.json",dict(strict=len(ix),registered=len(lock["all_ids"]),source_excluded_instructions=len(set(group)),carry=int(base.sum()),changed=(y!=0).sum(0).tolist(),possible_rescues=(y>0).sum(0).tolist(),possible_losses=(y<0).sum(0).tolist(),results=results,comparisons=pairs,lock_sha=digest(root/"held_lock.json")))

def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["fit","seal","score"]);p.add_argument("native",type=Path);p.add_argument("out",type=Path);p.add_argument("parent",type=Path)
    a=p.parse_args();torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    if a.phase=="score":analyze(a.native,a.out);return
    config=Path(__file__).with_name("protocol.json")
    parent=Refiner.load(a.parent)
    protocol=json.loads(config.read_text())
    if a.phase=="fit":
        shutil.copyfile(config,a.out/"protocol.json");run_fit(a.native,a.out,parent,protocol)
    else:seal(a.native,a.out,parent,protocol)

if __name__=="__main__":main()
