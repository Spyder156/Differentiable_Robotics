"""Build locally viewable camera pairs and source-basis representations from true rollouts."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from statistics import arm
from audit import write


def project_basis(rows):
    x=np.concatenate(rows).astype(np.float32)
    mean=x.mean(0);z=x-mean
    rng=np.random.default_rng(85412)
    omega=rng.normal(size=(z.shape[1],8)).astype("f")
    trial=z@omega
    for _ in range(2):
        trial=np.linalg.qr(trial,mode="reduced")[0]
        trial=z@(z.T@trial)
    q=np.linalg.qr(trial,mode="reduced")[0]
    _,sing,v=np.linalg.svd(q.T@z,full_matrices=False)
    axes=v[:3].T
    flips=np.sign(axes[np.argmax(abs(axes),axis=0),np.arange(3)])
    axes*=np.where(flips,flips,1)[None]
    frac=float(np.square(sing[:3]).sum()/max(1e-12,np.square(z).sum()))
    return mean,axes,frac


def fit_display(root,group,tag,reference):
    mode,seed,_=arm(tag)
    if str(group)=="pilot":
        folder=reference/"trials"/(mode+"_"+str(seed)) if reference else None
        why="Display PCA from that clock's historical layout12 observations, independently of this 8/41 pilot."
        keys=("state",)
    else:
        name=Path(group).parts
        qual=root.joinpath(*(name[:-2]+("qualification",name[-1]))) if len(name)>2 else root/"qualification"/name[-1]
        if name[0] in ("native_rate","rate_replication"):qual=root/"native_rate"/"source_check"/"9600"
        if name[0]=="reserve":qual=root/"intact"/"qualification"/name[-1]
        folder=qual/"trials"/f"{mode}_{seed}_live"
        why="Display PCA fit on six designated source-validation instructions at layout7. It never enters the control rule."
        keys=("front_tokens","wrist_tokens","state")
    if str(group).startswith(("native_rate/","rate_replication/")):
        why="Display PCA fit on the six independent native source-check instructions at layout26 after threshold selection."
    if not folder or not folder.exists():return None
    files=sorted(folder.glob("*.npz"))
    expected=40 if str(group)=="pilot" else 6
    if len(files)!=expected:return None
    bkey=hashlib.sha256((str(folder)+why+"|spatial-v2").encode()).hexdigest()[:16]
    location=root/"reader"/"bases"/(bkey+".npz")
    if location.exists():
        with np.load(location) as f:return {k:f[k] for k in f.files}
    values={k:[] for k in keys};meta={}
    for file in files:
        with np.load(file) as d:
            for k in keys:
                x=d[k].reshape(len(d[k]),-1)
                ids=np.unique(np.rint(np.linspace(0,len(x)-1,min(len(x),40))).astype(int))
                values[k].append(x[ids])
                if k in ("front_tokens","wrist_tokens"):
                    values.setdefault(k+"_cell",[]).append(d[k][ids,1:,:].reshape(-1,32))
            if "candidate_surface" in d:
                values.setdefault("local_path",[]).append(d["candidate_surface"][::8].reshape(-1,96))
    for k,x in values.items():
        mu,axis,frac=project_basis(x);meta[k+"_mean"]=mu;meta[k+"_axes"]=axis;meta[k+"_fraction"]=frac
        if k.endswith("_cell"):
            scores=(np.concatenate(x).astype("f")-mu)@axis
            meta[k+"_limits"]=np.quantile(scores,[.01,.99],axis=0).astype("f")
    meta["provenance"]=why;meta["episodes"]=[f.stem for f in files]
    location.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(location,**meta)
    return meta


def encode(top,group,row,basis):
    g=str(group.relative_to(top));tag,case=row["tag"],row["id"]
    base=top/"reader"/"captures"/g/tag;base.mkdir(parents=True,exist_ok=True)
    out=base/(case+".js");photo=base/(case+".jpg")
    version=base/"encoding_version.txt"
    current="Source-calibrated color and absolute finger displacement, display version 3.\n"
    if not version.exists() or version.read_text()!=current:version.write_text(current)
    if out.exists() and photo.exists() and out.stat().st_mtime_ns>=version.stat().st_mtime_ns:return
    with np.load(group/row["path"],allow_pickle=False) as d:
        f,w=d["rgb"],d["wrist_rgb"];n,h,ww,_=f.shape
        canvas=Image.new("RGB",(8*ww*2,((n+7)//8)*h))
        for j,(a,b) in enumerate(zip(f,w)):
            canvas.paste(Image.fromarray(np.concatenate((a,b),1)),(j%8*ww*2,j//8*h))
        photo_tmp=photo.with_suffix('.part.jpg')
        canvas.save(photo_tmp,quality=84,optimize=True)
        photo_tmp.replace(photo)
        coords={};explained={};cells={}
        for k in ("state","front_tokens","wrist_tokens"):
            if k not in d or k+"_axes" not in basis:continue
            x=d[k].reshape(len(d[k]),-1).astype("f")
            coords[k]=np.round((x-basis[k+"_mean"])@basis[k+"_axes"],3).tolist()
            explained[k]=round(float(basis[k+"_fraction"]),4)
            ck=k+"_cell"
            if ck+"_axes" in basis:
                frame_idx=d["frames"][:-1].astype(int)
                regions=d[k][frame_idx,1:,:].astype("f")
                reduced=(regions-basis[ck+"_mean"])@basis[ck+"_axes"]
                low,high=basis[ck+"_limits"]
                img=np.rint(255*np.clip((reduced-low)/np.maximum(high-low,1e-7),0,1)).astype("uint8")
                cells[k]=base64.b64encode(img.tobytes()).decode("ascii")
        geometry=[];paths={}
        if "candidate_tick" in d:
            arr=d["candidate_surface"].astype("f")
            if "local_path_axes" in basis:
                xyz=(arr-basis["local_path_mean"])@basis["local_path_axes"]
                paths={int(tick):p for tick,p in zip(d["candidate_tick"],np.round(xyz,3).tolist())}
                explained["local_path"]=round(float(basis["local_path_fraction"]),4)
            d0=arr[:,1]-arr[:,0];d1=arr[:,2]-arr[:,1]
            den=np.linalg.norm(d0,axis=1)*np.linalg.norm(d1,axis=1)
            cosine=np.divide((d0*d1).sum(1),den,out=np.ones(len(arr),dtype="f"),where=den>1e-9)
            angles=np.degrees(np.arccos(np.clip(cosine,-1,1)))
            for t,v,b,theta in zip(d["candidate_tick"],d["candidate_replay"],d["candidate_threshold"],angles):
                geometry.append([int(t),round(float(v),4),round(float(b),4),round(float(theta),1)])
        extra=json.loads(str(d["donor_link"]))
        if extra and "durations" in extra:donor=dict(id=extra["id"],durations=extra["durations"],steps=extra["steps"])
        elif extra:donor=dict(id="six source instructions",mean=extra["task_balanced_mean_complete_duration"],intervals=extra["total_completed_intervals"])
        else:donor=None
        doc=dict(tag=tag,id=case,title=str(d["task_name"]),frames=d["frames"].tolist(),w=ww,h=h,
                image=str(photo.relative_to(top/"reader")),n=int(d["steps"]),launch=d["launch"].tolist(),
                qjaw=np.round(1000*abs(d["q"][:,6]-d["q"][:,7]),1).tolist(),actjaw=d["a"][:,6].astype(int).tolist(),
                success=bool(d["success"]),free=bool(len(d["terminals"])),lift=bool(row["lift"]),dataset=g,
                coords=coords,explained=explained,cells=cells,local_paths=paths,basis=str(basis["provenance"]),geometry=geometry,donor=donor,
                shift=json.loads(str(d["shift"])),native=str((group/row["path"]).relative_to(top)))
        tmp=out.with_suffix('.part')
        tmp.write_text("window.NATIVE_TAPES["+json.dumps(g+"|"+tag+"|"+case)+"]="+json.dumps(doc,separators=(",",":"),allow_nan=False)+";\n")
        tmp.replace(out)


def paired_view(r):
    if not r:return {}
    keep=("n","tasks","seeds","gain","loss","delta_pp","task_cluster_95_pp","same_checkpoint","all_start_hashes_equal")
    doc={k:r[k]for k in keep}
    for side in ("a","b"):doc[side]={k:r[side][k]for k in ("n","goals","queries","calls_per_100","mean_calls")}
    if "lineage" in r:doc["strict"]=r["lineage"]["strict"]
    if "equal_mean_paid_queries" in r:
        doc["budgets"]={k:({"a":v["a"]["success"],"b":v["b"]["success"],"delta_pp":v["delta_pp"],"ci":v["task_cluster_95_pp"]} if v["in_support"] else None) for k,v in r["equal_mean_paid_queries"].items()}
    return doc


def build(root,reference=None,only=None):
    reader=root/"reader";reader.mkdir(exist_ok=True);catalog={}
    for path in sorted(root.rglob("scores.json")):
        if path.parent==reader:continue
        group=path.parent;rel=str(group.relative_to(root))
        if only and only!=rel:continue
        result=json.loads(path.read_text());cases={};available=set();by_model={}
        for row in result.get("cases",[]):
            tag=row["tag"];mode,seed,_=arm(tag)
            key=(mode,seed)
            if key not in by_model:by_model[key]=fit_display(root,rel,tag,reference)
            basis=by_model[key]
            if basis is None:continue
            encode(root,group,row,basis)
            available.add(tag);cases.setdefault(row["id"],[]).append(tag)
        catalog[rel]=dict(cases={k:sorted(v) for k,v in cases.items()},tags=sorted(available),
              summary={t:r["all"] for t,r in result["tags"].items()},pairs={k:{label:paired_view(rec)for label,rec in v.items()}for k,v in result["pairs"].items()},
              completed=result["completed"])
    files=reader/"catalog.js"
    if only and files.exists():
        prefix="window.CATALOG=";prior=json.loads(files.read_text()[len(prefix):].strip().rstrip(";"))
        prior.update(catalog);catalog=prior
    tmp=files.with_suffix(".part");tmp.write_text("window.CATALOG="+json.dumps(catalog,separators=(",",":"))+";\n");tmp.replace(files)
    shutil.copyfile(Path(__file__).with_name("viewer.html"),reader/"index.html")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--reference",type=Path)
    p.add_argument("--only");a=p.parse_args();build(a.root,a.reference,a.only)
