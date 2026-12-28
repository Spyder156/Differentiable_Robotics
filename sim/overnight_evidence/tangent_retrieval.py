"""Leave-object-family/instruction/tape-out retrieval from signed, full-dimensional changes of tangent."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from bank import R
from packed_bank import Bank
from observer import Observer
from turns import LANDMARKS,WIDTHS,cut_indices,extract
from train import savejson,digest

S=R/"turn_retrieval"
def family(n):
    s=str(n).rsplit("_",1)[0]
    if "mug" in s:return "mug"
    if "bowl" in s:return "bowl"
    if "moka_pot" in s:return "moka_pot"
    return s
def one(s,stage,display=None):
    return np.argsort(-s,kind="stable")[:stage]
def files(bank,kind):
    d=[];c=[];v=[];qs=[];cmd=[];labs=[];parent=[];fam=[];timecode=[];valid_phys=[]
    for i,r in enumerate(bank.rows):
        task=r["task_name"];labs.append(int(bank.outcomes[i,bank.targets[i]]));fam.append(family(bank.objects[i][bank.targets[i]]))
        parent.append(r["case"]);x=bank.data["q"][i,:bank.lengths[i]].cpu().numpy();u=bank.data["prev"][i,:bank.lengths[i]].cpu().numpy()
        ticks=bank.ticks[i,:bank.lengths[i]];meta={k:bank.events[k][i] for k in LANDMARKS}
        if kind=="raw":
            with np.load(R/"turns/raw"/r["split"]/(r["id"]+".npz")) as f:out={k:f[k] for k in f.files}
        else:out=extract(x if kind=="proprio" else u,ticks,meta)
        d.append(out["turn"]);c.append(out["chord"]);v.append(out["valid"])
        # Use exactly the applied 7D commands adjacent to the reference event and its elapsed clock, independent of outcome.
        tcmd=[]
        for k in LANDMARKS:
            for h in WIDTHS:
                at=meta[k];jj=np.searchsorted(ticks,at+h+np.arange(-16,1,2),side="right")-1;jj=jj.clip(0,len(u)-1)
                tcmd.append(np.r_[u[jj].flatten(),(at-meta["ref_close"])/20.])
        timecode.append(tcmd)
    return dict(turn=np.asarray(d),chord=np.asarray(c),valid=np.asarray(v),cmd=np.asarray(timecode),y=np.asarray(labs),family=np.asarray(fam),tape=np.asarray(parent),
                task=np.asarray([r["task_name"] for r in bank.rows]),group=np.asarray([r["group"] for r in bank.rows]),ids=np.asarray([r["id"] for r in bank.rows]))

@torch.inference_mode()
def scenarios(bank,net,readout_null=False):
    typ=[];ch=[];valid=[];allids=np.arange(bank.N)
    for k in LANDMARKS:
        for h in WIDTHS:
            hs=[]
            for off in (-h,0,h):
                layers=[]
                for i in range(0,bank.N,56):
                    ix=allids[i:i+56];end=bank.time(ix,k,off);args,_=bank.batch(ix,end)
                    with torch.autocast("cuda",torch.bfloat16):v=net(*args,keep=True)[2]
                    layers.append(v.float().cpu().numpy())
                hs.append(np.concatenate(layers))
            z=np.stack(hs,1)
            if readout_null:
                # Remove only the trained outcome readout subspace, without using target recordings to fit a basis.
                weights=net.out.weight.detach().float().cpu().numpy()
                _,s,rows=np.linalg.svd(weights,full_matrices=False)
                rows=rows[s>max(weights.shape)*np.finfo(np.float32).eps*s.max()]
                z=z-(z@rows.T)@rows
            w=np.diff(z,axis=1);n=np.linalg.norm(w,axis=-1);t=w/np.maximum(n[:,:,None],1e-10)
            ok=n.min(1)>1e-6
            for i in allids:ok[i]&=cut_indices(bank.ticks[i,:bank.lengths[i]],int(bank.events[k][i]),h) is not None
            typ.append((t[:,1]-t[:,0]).astype(np.float16));ch.append((z[:,2]-z[:,0]).astype(np.float16));valid.append(ok)
    return np.stack(typ,1),np.stack(ch,1),np.stack(valid,1)

def eligible(source,query,landmark,max_neighbors=96):
    x=source["cmd"][:,landmark];y=query["cmd"][:,landmark];std=x.std(0).clip(.10)
    out=[]
    hashed=np.array([int(hashlib.sha256(str(k).encode()).hexdigest()[:8],16) for k in source["ids"]])
    for i in range(len(y)):
        mask=(source["task"]!=query["task"][i])&(source["family"]!=query["family"][i])&(source["tape"]!=query["tape"][i])&source["valid"][:,landmark]
        idx=np.flatnonzero(mask);dist=np.sum(((x[idx]-y[i])/std)**2,axis=1)
        ix=idx[np.lexsort((hashed[idx],dist))]
        if max_neighbors is not None:ix=ix[:max_neighbors]
        if len(ix):
            assert not any(source["task"][ix]==query["task"][i]) and not any(source["family"][ix]==query["family"][i]) and not any(source["tape"][ix]==query["tape"][i])
        out.append(ix)
    return out

def clas(query,src,sc,ok,permutations=499):
    ix=np.flatnonzero(ok);yy=query["y"];groups={}
    for j in ix:groups.setdefault(query["group"][j],[]).append(int(j))
    pairs=np.asarray([(j,k) for g in groups.values() for a,j in enumerate(g) for k in g[:a]],int)
    if not len(pairs):return dict(n=len(ix),opposite_pairs=0)
    a,b=pairs.T;valid=yy[a]!=yy[b];dd=sc[a]-sc[b];dy=yy[a]-yy[b]
    w=np.where(abs(dd)<1e-7,.5,(dd*dy>0).astype(float));groupsused=int(len(set(query["group"][a[valid]])))
    if not valid.any():return dict(n=len(ix),opposite_pairs=0)
    done=float(w[valid].mean());fa=query["family"][a[valid]];names=sorted(set(fa));by={n:float(w[valid][fa==n].mean()) for n in names}
    count=np.array([(fa==n).sum() for n in names]);hits=np.array([w[valid][fa==n].sum() for n in names])
    rng=np.random.default_rng(808);z=rng.integers(len(names),size=(3000,len(names)));ci=np.quantile(hits[z].sum(1)/count[z].sum(1),[.025,.975])
    # Permute complete episode labels within the matched group and leave all command, time and object metadata unchanged.
    rng=np.random.default_rng(1776);perm=np.tile(yy,(permutations,1))
    for gg in groups.values():
        g=np.asarray(gg);order=np.argsort(rng.random((permutations,len(g))),axis=1);perm[:,g]=yy[g][order]
    pd=perm[:,a]-perm[:,b];vv=pd!=0;ww=np.where(abs(dd)<1e-7,.5,(pd*dd>0).astype(float))
    null=(ww*vv).sum(1)/np.maximum(1,vv.sum(1));p=float((1+(null>=done-1e-12).sum())/(1+len(null)))
    return dict(n=len(ix),positives=int(yy[ix].sum()),opposite_pairs=int(valid.sum()),groups=groupsused,concordance=done,family95=ci.tolist(),family_scores=by,
               auc=float(roc_auc_score(yy[ix],sc[ix])) if len(set(yy[ix].tolist()))==2 else None,balanced_accuracy_at_half=float(.5*((sc[ix][yy[ix]==1]>=.5).mean()+(sc[ix][yy[ix]==0]<.5).mean())) if len(set(yy[ix].tolist()))==2 else None,permutation_p=p,null_mean=float(null.mean()),null95=np.quantile(null,[.025,.975]).tolist())

def evaluate(source,query,label):
    ans={};bycard={}
    for j in range(4):
        entire=eligible(source,query,j,None);gallery=[x[:96] for x in entire];tag=LANDMARKS[j//2]+"_h"+str(WIDTHS[j%2])
        for kind in ("turn","chord"):
            def matrix(d):
                a=torch.as_tensor(d[kind][:,j].astype(np.float32),device="cuda");return torch.nn.functional.normalize(a,dim=1,eps=1e-7)
            sims=(matrix(query)@matrix(source).T).cpu().numpy()
            for direction,pool,label in (("signed",gallery,"signed"),("unsigned",gallery,"unsigned"),("signed",entire,"signed_full_gallery")):
                score=np.zeros(len(query["y"]),float);valid=query["valid"][:,j].copy();counts=[];classes=[]
                for i,gg in enumerate(pool):
                    if not len(gg) or not valid[i]:valid[i]=False;continue
                    # Ties resolve identically and independently of episode outcomes.
                    si=sims[i,gg] if direction=="signed" else abs(sims[i,gg]);js=one(si,5);w=np.exp(10*(si[js]-si[js].max()));score[i]=np.average(source["y"][gg[js]],weights=w)
                    counts.append(len(gg));classes.append(int(source["y"][gg].sum()))
                key=tag+"/"+kind+"/"+label
                ans[key]=clas(query,source,score,valid);ans[key]["neighbor_gallery_range"]=[int(min(counts)),int(max(counts))] if counts else []
                ans[key]["positive_source_range"]=[int(min(classes)),int(max(classes))] if classes else []
                if j==2 and label=="signed":
                    bycard[kind]=score;bycard["valid_"+kind]=valid
    return ans,bycard

def main():
    p=argparse.ArgumentParser();p.add_argument("--representation",required=True);x=p.parse_args();name=x.representation;S.mkdir(exist_ok=True)
    splits=["train","newlayout","newtask"];banks={k:Bank(k,"cuda") for k in splits};rawtype=name in ("raw","proprio","commands")
    feat={k:files(b,name if rawtype else "commands") for k,b in banks.items()}
    if not rawtype:
        null=name.startswith("shuffled_");uniform=name.startswith("uniform_");rand=name.startswith("initial_")
        orth=name.startswith("orthogonal_");stem=name.removeprefix("uniform_").removeprefix("shuffled_").removeprefix("initial_").removeprefix("orthogonal_");ck=R/("observers_shuffled" if null else "observers_permuted" if uniform else "observers_unpaired")/(stem+".pt");doc=torch.load(ck,map_location="cpu",weights_only=True)
        torch.manual_seed(doc["seed"]);net=Observer(doc["mode"]).cuda().eval()
        if rand:
            net.q_mean.copy_(doc["state"]["q_mean"].cuda());net.q_std.copy_(doc["state"]["q_std"].cuda())
        else:net.load_state_dict(doc["state"])
        assert json.loads(ck.with_suffix(".json").read_text())["unpaired"]
        for k,bank in banks.items():feat[k]["turn"],feat[k]["chord"],feat[k]["valid"]=scenarios(bank,net,orth)
    for k in splits[1:]:
        out=S/(name+"_"+k+".json")
        if out.exists():continue
        s,vals=evaluate(feat["train"],feat[k],name);savejson(out,dict(rep=name,split=k,coordinates=int(feat[k]["turn"].shape[-1]),landmarks=list(LANDMARKS),widths=WIDTHS,
               observer_sha=None if rawtype else digest(ck),protocol_sha=digest(R/"tangent_protocol.json"),tests=s))
        np.savez_compressed(out.with_suffix(".npz"),ids=feat[k]["ids"],y=feat[k]["y"],**vals)
        print("TURN",name,k,s["ref_lift_h4/turn/signed"].get("concordance"),flush=True)
if __name__=="__main__":main()
