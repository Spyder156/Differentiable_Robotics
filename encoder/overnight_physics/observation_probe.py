"""After freezing visual encoders, measure object identity and actual physical finger-object events."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from servo_head import load,ridge,predict
from streams import FrameReader,digest,write,wait,shift
from fit import TECHNIQUES,SEEDS
from motion import PATH


def cases(root,kind):
    source=root/kind/"manifest.json";wait(source)
    if kind=="semantic":
        m=json.loads(source.read_text());return [dict(r,part=p,key=Path(r["path"]).stem,task="two_mug") for p,rows in m.items() for r in rows]
    m=json.loads(source.read_text());return [dict(r,part=r["split"],path=r["split"]+"/"+r["id"]+".npz",key=r["id"],task=r["task_name"]) for r in m["rows"]]


def save(destination,**a):
    tmp=destination.with_suffix(".partial")
    with tmp.open("wb") as f:np.savez_compressed(f,**a)
    tmp.replace(destination)


def acquire(root,kind):
    rows=cases(root,kind);store=root/"observation_cells"/kind;store.mkdir(exist_ok=True,parents=True)
    reader=FrameReader(root);done=set();start=time.monotonic()
    while len(done)<len(rows):
        added=False
        for r in rows:
            key=r["key"];src=root/kind/r["path"];out=store/(key+".npz")
            if key in done or not src.exists():continue
            if not out.exists():
                with np.load(src) as f:
                    rgb=f["rgb"]
                    if kind=="semantic":
                        T=len(rgb);prev=f["prev_action"]
                        path=np.zeros((T,PATH,7),np.float32);path[1:,0]=prev[1:];mask=np.zeros((T,PATH),bool);mask[1:,0]=True
                        sec=np.arange(T,dtype="float32")/20;truth=np.full(T,r["label"]);q=f["proprio"]
                    else:
                        ticks=f["ticks"];indices=f["idx"];actions=f["actions"];T=len(indices)
                        path=np.zeros((T,PATH,7),np.float32);mask=np.zeros((T,PATH),bool)
                        for i in range(1,T):
                            seq=actions[indices[i-1]:indices[i]];assert len(seq)<=PATH;path[i,:len(seq)]=seq;mask[i,:len(seq)]=True
                        sec=(ticks-ticks[0]).astype("float32")/20;truth=f["label"];q=f["q"]
                    cells=reader(rgb)
                    # True same-time digital shift of each exact frame; no floor/ceil manipulation by labels.
                    alt=reader(np.stack([shift(x,"event/nuisance/"+str(i%5)) for i,x in enumerate(rgb)])) if kind=="semantic" else np.empty(0)
                    save(out,cells=cells,opt=alt,path=path,mask=mask,sec=sec,truth=truth,q=q)
            done.add(key);added=True
            if len(done)%100==0:print(kind,len(done),"/",len(rows),round(time.monotonic()-start),flush=True)
        if not added:time.sleep(8)
    result=root/"results"/(kind+"_audit");result.mkdir(exist_ok=True);write(result/"acquisition.json",dict(roster=digest(root/kind/"manifest.json"),files={r["key"]:digest(store/(r["key"]+".npz")) for r in rows},source=digest(Path(__file__))))

@torch.inference_mode()
def series(model,d,mode):
    x=torch.as_tensor(d["opt"] if mode=="optical" else d["cells"],device="cuda").float()
    if mode=="held_image":x=x[:1].expand_as(x)
    u=torch.tensor(d["path"],device="cuda");mask=torch.tensor(d["mask"],device="cuda")
    if mode=="no_command":mask=torch.zeros_like(mask)
    sec=torch.tensor(d["sec"],device="cuda");n=len(x)
    # No repeated left padding. A model sees only the observations that physically exist.
    indices=torch.arange(n,device=x.device)
    zs=[]
    for h in range(1,min(5,n)+1):
        end=indices[h-1:] if h==5 else indices[h-1:h]
        ix=end[:,None]-torch.arange(h-1,-1,-1,device=x.device)[None];ms=mask[ix].clone();ms[:,0]=False
        zs.append(model(x[ix],u[ix],ms,sec[ix]-sec[ix][:,:1])[:,-1])
    return torch.cat(zs)


def features(model,data,mode,kind):
    z=series(model,data,mode);delta=z-z[torch.arange(len(z),device=z.device).sub(2).clamp_min(0)]
    prs=set_regions(z,delta);y=torch.tensor(data["truth"],device="cuda")
    if kind=="semantic":
        # One independently labelled endpoint per complete mechanical prefix.
        prs={k:v[-3:].mean(0)[None] for k,v in prs.items()};y=torch.eye(3,device=z.device)[y[-1:].long()]
    return prs,y.float()

def set_regions(z,d):
    return dict(scene=torch.cat([z[:,0],d[:,0]],1),local=torch.cat([z[:,1:].flatten(1),d[:,1:].flatten(1)],1),
                all=torch.cat([z.flatten(1),d.flatten(1)],1))

def metric(label,score,kind):
    a=label.detach().cpu().numpy();p=score.detach().cpu().numpy()
    if kind=="semantic":
        truth=a.argmax(1);pred=p.argmax(1);return dict(accuracy=float(np.mean(truth==pred)),macro=float(np.mean([np.mean(pred[truth==i]==i) for i in np.unique(truth)])))
    AP=[];base=[]
    for j in range(p.shape[1]):
        y=a[:,j];ix=np.argsort(-p[:,j],kind="stable");v=y[ix];AP.append(float((v*np.cumsum(v)/(1+np.arange(len(v)))).sum()/max(1,v.sum())));base.append(float(y.mean()))
    return dict(AP=AP,prevalence=base)

def collect(model,entries,cache,kind,mode):
    xx={};yy=[];ids=[]
    for idx,r in enumerate(entries):
        v,y=features(model,cache[r["key"]],mode,kind);yy.append(y);ids.extend([idx]*len(y))
        for k,x in v.items():xx.setdefault(k,[]).append(x)
    return {k:torch.cat(x) for k,x in xx.items()},torch.cat(yy),np.array(ids)


def probe(root,kind):
    p=root/"results"/(kind+"_audit");wait(p/"acquisition.json");wait(root/"results/fit_lock.json");rows=cases(root,kind)
    cache={}
    for r in rows:
        with np.load(root/"observation_cells"/kind/(r["key"]+".npz")) as f:cache[r["key"]]={k:f[k] for k in f.files if k!="q"}
    grouped={x:[r for r in rows if r["part"]==x] for x in sorted({r["part"] for r in rows})}
    for seed in SEEDS:
        for arm in TECHNIQUES:
            name=f"{arm}_{seed}";dest=p/(name+".json")
            if dest.exists():continue
            model=load(root,arm,seed);src,truth,_=collect(model,grouped["train"],cache,kind,"clean");val,vy,_=collect(model,grouped["validation"],cache,kind,"clean")
            trained={};choices={}
            for region in src:
                scores=[]
                # For large source sets match each trajectory's order, use every second observed tick for fit.
                stride=2 if kind=="evidence" else 1
                for lam in (.003,.03,.3,3.):
                    reg=ridge(src[region][::stride],truth[::stride],lam);v=metric(vy,predict(val[region],reg),kind)
                    scores.append((float(v["macro"] if kind=="semantic" else np.mean(v["AP"])),lam,reg))
                i=max(range(len(scores)),key=lambda j:scores[j][0]);trained[region]=scores[i][2];choices[region]=dict(lambda_=scores[i][1],calibration=[j[:2] for j in scores])
            ck=p/(name+".pt");torch.save({k:{v:b.cpu() for v,b in reg.items()} for k,reg in trained.items()},ck)
            write(p/(name+".source.json"),dict(chosen=choices,sha=digest(ck),visual=digest(root/"results/models"/(name+".pt")),acquisition=digest(p/"acquisition.json")))
            del src,val
            summary={};raw={}
            for part,group in grouped.items():
                if part=="train":continue
                task=np.array([r["task"] for r in group]);modes=["clean","no_command","held_image"]+(["optical"] if kind=="semantic" else [])
                for mode in modes:
                    x,y,ids=collect(model,group,cache,kind,mode);k=part+"_"+mode
                    by={};raw[k+"_ids"]=ids;raw[k+"_truth"]=y.cpu().numpy().astype("uint8")
                    for region,reg in trained.items():
                        sc=predict(x[region],reg);by[region]=dict(overall=metric(y,sc,kind),tasks={str(t):metric(y[task[ids]==t],sc[task[ids]==t],kind) for t in sorted(set(task))})
                        raw[k+"_"+region]=sc.half().cpu().numpy()
                    summary[k]=by;del x
            save(p/(name+"_scores.npz"),**raw);write(dest,dict(model=name,summary=summary,calibration=choices,order={k:[r["key"] for r in rows] for k,rows in grouped.items()}))
            print(kind,name,flush=True)
    write(p/"complete.json",dict(results={f"{a}_{s}":digest(p/f"{a}_{s}.json") for a in TECHNIQUES for s in SEEDS}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("kind",choices=["evidence","semantic"]);p.add_argument("mode",choices=["cache","probe"]);a=p.parse_args();torch.set_num_threads(1)
    (acquire if a.mode=="cache" else probe)(a.root,a.kind)
