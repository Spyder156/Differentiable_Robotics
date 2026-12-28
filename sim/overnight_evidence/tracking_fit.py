"""Select a reference-memory visual localizer on independent source states and seal prospective action choices."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train import digest,savejson
R=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"));D=R/"tracking";S=R/"recovery"


def read_data(split):
    fns=sorted((D/"fit"/split).glob("*.npz"));x=[];cs=[];y=[];task=[]
    for p in fns:
        with np.load(p) as f:
            if "eligible" in f.files and not bool(f["eligible"]):continue
            x.append(f["features"]);cs.append(f["candidates"]);y.append(f["truth_xy"]);task.append(str(f["task_name"]))
    return tuple(map(np.float32,(x,cs,y)))+(np.array(task),)

def stats(pred,y,tasks):
    mm=1000*np.linalg.norm(pred-y,axis=1)
    return dict(n=len(mm),median_mm=float(np.median(mm)),mean_mm=float(mm.mean()),p90_mm=float(np.quantile(mm,.9)),
                task_mean_mm={k:float(mm[tasks==k].mean()) for k in sorted(set(tasks))})

def fit():
    torch.set_num_threads(1);torch.manual_seed(951)
    x,c,y,tasks=read_data("train");v,vc,vy,vtask=read_data("validation")
    assert len(list((D/"fit/train").glob("*.npz")))==360 and len(list((D/"fit/validation").glob("*.npz")))==120
    assert len(x)>0 and len(v)>0
    mean=x.mean(0);scale=x.std(0).clip(.02)
    trainx=torch.from_numpy((x-mean)/scale);trainc=torch.from_numpy(c);trainy=torch.from_numpy(y)
    valx=torch.from_numpy((v-mean)/scale)
    rng=np.random.default_rng(8201);best=np.inf;history=[];selected=None
    for wide,decay in ((16,.01),(48,.02)):
        torch.manual_seed(951)
        net=nn.Sequential(nn.Linear(x.shape[1],wide),nn.ReLU(),nn.Linear(wide,3));opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=decay)
        for epoch in range(1,301):
            for ids in np.array_split(rng.permutation(len(x)),8):
                weights=net(trainx[ids]).softmax(-1);pred=(weights[:,:,None]*trainc[ids]).sum(1)
                # All cases retain equal importance. Millimeter Euclidean risk guards against large false relocations.
                loss=(torch.sqrt(((pred-trainy[ids])*1000).square().sum(-1)+4)-2).mean()
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (25,50,100,200,300):
                w=net(valx).softmax(-1).detach().numpy();pv=(w[:,:,None]*vc).sum(1)
                s=stats(pv,vy,vtask);history.append(dict(width=wide,epoch=epoch,validation=s))
                if s["mean_mm"]<best:
                    best=s["mean_mm"];selected=dict(width=wide,epoch=epoch)
                    saved=dict(mean=mean,scale=scale,w0=net[0].weight.detach().numpy().copy(),b0=net[0].bias.detach().numpy().copy(),
                               w1=net[2].weight.detach().numpy().copy(),b1=net[2].bias.detach().numpy().copy())
    tmp=D/"tracker.part"
    with tmp.open("wb") as f:np.savez_compressed(f,**saved)
    tmp.replace(D/"tracker.npz")
    from tracking_policy import VisualTracker
    with np.load(D/"tracker.npz") as f:infer=VisualTracker(f)
    predictions=np.array([infer.choose(a,b)[0] for a,b in zip(v,vc)])
    base={"initial":vc[:,0],"current":vc[:,2],"bounded":np.where((np.linalg.norm(vc[:,0]-vc[:,2],axis=1)<=.035)[:,None],vc[:,2],vc[:,0]),"learned":predictions}
    savejson(D/"fit.json",dict(train=len(x),validation=len(v),early_terminal_train=360-len(x),early_terminal_validation=120-len(v),selected=selected,history=history,
           validation_methods={k:stats(p,vy,vtask) for k,p in base.items()},model_sha256=digest(D/"tracker.npz"),
           protocol_sha256=digest(D/"protocol.json"),supervised_training_only_origins=digest(D/"training_only_origins.json")))
    print("FIT",selected,{k:round(stats(a,vy,vtask)["mean_mm"],2) for k,a in base.items()},flush=True)

def lock():
    if (D/"decision_lock.json").exists():
        print("Existing frozen decisions",digest(D/"decision_lock.json"),flush=True)
        return
    assert not any((D/"paths/test").glob("*.npz"))
    from recovery_reader import Reader
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");engine=Reader()
    parent=json.loads((S/"decision_lock.json").read_text());proto=json.loads((D/"protocol.json").read_text());results={}
    members=sorted((D/"prefix/test").glob("*.npz"));assert len(members)==proto["counts"]["test"]
    for path in members:
        with np.load(path) as f:
            allow=("rgb","wrist","q","prev","ticks","instruction","target","source_close","decision","initial","group")
            d={k:f[k] for k in allow};available=bool(f["decision_available"]) if "decision_available" in f.files else True
        pp=engine.predict(engine.extract(d),int(d["source_close"]),int(d["decision"])) if available else {m:[None]*5 for m in engine.models}
        results[path.stem]=dict(scores=pp,available=available,initial=str(d["initial"]),group=str(d["group"]))
    policies={}
    for mode in ("prefix_all","causal_all","prefix_vision","prefix_state","last_all"):
        threshold=parent["rules"][mode+"_decision_b50"]["threshold"]
        policies[mode]={k:v["available"] and v["scores"][mode][0]<threshold for k,v in results.items()}
    for name,flag in (("always",True),("never",False)):policies[name]={k:flag for k in results}
    random={}
    for group in sorted(set(v["group"] for v in results.values())):
        keys=sorted([k for k,v in results.items() if v["group"]==group],key=lambda k:hashlib.sha256(("tracking-allocation-"+k).encode()).hexdigest())
        count=sum(policies["prefix_all"][k] for k in keys);random.update({k:i<count for i,k in enumerate(keys)})
    policies["equal_count_hash"]=random
    write=dict(scores=results,choices=policies,original_gate_lock=digest(S/"decision_lock.json"),weights=digest(D/"tracker.npz"),
               roster=digest(D/"manifest.jsonl"),protocol=digest(D/"protocol.json"),live_cases=27,
               main="prefix_all frozen original-source threshold at source lift +6, newly trained three-frame visual tracker if called")
    savejson(D/"decision_lock.json",write)
    print("FROZEN",len(results),sum(policies["prefix_all"].values()),flush=True)

if __name__=="__main__":
    import sys
    {"fit":fit,"lock":lock}[sys.argv[1]]()
