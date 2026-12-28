"""Source-calibrated physical readout on fresh cardinal and never-trained combined commands."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from product_train import ARMS,SEEDS
from product_model import Product
from streams import FrameReader,digest,write,wait,shift
from servo_head import ridge,predict
from data import Dataset,robot

@torch.inference_mode()
def cache(root):
    base=root/"results/product";wait(base/"protocol.json");plan=json.loads((base/"protocol.json").read_text())
    workspace=root/"product_cells";workspace.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;reader=FrameReader(root)
    for c in plan["cases"]:
        p=root/"product_data"/(c["key"]+".npz");wait(p);dest=workspace/p.name
        if dest.exists():continue
        d=np.load(p);rgb=np.concatenate([d["history"],d["end"].reshape(-1,224,224,3)])
        opt=np.stack([shift(im,c["key"]+"/same-frame/"+str(j if j<4 else 4+(j-4)%2)) for j,im in enumerate(rgb)])
        f=reader(np.concatenate([rgb,opt])).reshape(2,len(rgb),17,32)
        np.savez_compressed(dest,h=f[:,:4],end=f[:,4:].reshape(2,len(d["commands"]),2,17,32),q=d["q"],q0=d["q0"],u=d["past"],commands=d["commands"],fork=d["fork"])
    write(base/"cells.json",dict(files={r["key"]:digest(workspace/(r["key"]+".npz")) for r in plan["cases"]},precision="strict FP32 original v1c acquisition, final cells FP16; identical pixels for every product arm"))

def fresh_batch(data,h,mode):
    n=len(data);k=data[0]["commands"].shape[0];i=(4,8).index(h);v=int(mode=="shifted")
    def pt(k):return torch.tensor(np.stack([e[k] for e in data]),device="cuda").float()
    hist=pt("h")[:,v];end=pt("end")[:,v,:,i];past=pt("u");cmd=pt("commands")
    if mode=="held_image_known":end=hist[:,-1,None].expand_as(end)
    x=torch.cat([hist[:,None].expand(n,k,-1,-1,-1),end[:,:,None]],2)
    u=x.new_zeros(n,k,5,8,7);m=torch.zeros(n,k,5,8,device="cuda",dtype=torch.bool)
    if mode!="no_commands":u[:,:,1:4,:4]=past.reshape(n,1,3,4,7);m[:,:,1:4,:4]=True
    if mode in ("known_command","held_image_known"):u[:,:,4,:h]=cmd[:,:,None];m[:,:,4,:h]=True
    sec=x.new_tensor([0,4,8,12,12+h]).expand(n,k,5)/20
    return dict(x=x,u=u,mask=m,sec=sec,delta_q=robot(pt("q")[:,:,h-1])-robot(pt("q0"))[:,None])

def featurize(m,b,R):
    x=b["x"];n,k,t,c,d=x.shape
    z=m(x.reshape(-1,t,c,d),b["u"].reshape(-1,t,8,7),b["mask"].reshape(-1,t,8),b["sec"].reshape(-1,t)).reshape(n,k,t,17,64)
    assert torch.equal(z[...,:32],x)
    def project(v):return torch.cat([v[...,:32].flatten(-2)@R,v[...,32:].flatten(-2)@R],-1)
    start=project(z[:,:,-2]);end=project(z[:,:,-1]);return torch.cat([end-start,start],-1),b["delta_q"]*1000

@torch.inference_mode()
def source(ds,model,part,h,R):
    ids=ds.fork_groups[part];x=[];y=[]
    for j in range(0,len(ids),9):
        xx,yy=featurize(model,ds.fork_batch(ids[j:j+9],h,0,True),R);x.append(xx);y.append(yy)
    return torch.cat(x),torch.cat(y)

def metrics(pred,q):
    k=torch.arange(7,device=q.device);acc=(pred[:,:7,:7].argmax(-1)==k).float().mean(1)
    e=pred[:,:,7:]-q
    def score(a):return [a[:,:,:3].norm(dim=-1).mean(1),a[:,:,3].abs().mean(1)]
    out=[acc,*score(e[:,:7])]
    if e.shape[1]>7:out+=score(e[:,7:])
    return torch.stack(out,1)

def load(root,a,seed):
    p=root/"results/product/models"/f"{a}_{seed}.pt";d=torch.load(p,weights_only=True,map_location="cuda");m=Product(a).cuda().eval();m.load_state_dict(d["m"]);return m

@torch.inference_mode()
def audit(root):
    base=root/"results/product";wait(base/"frozen.json");ds=Dataset(root);R=torch.randn(544,160,device="cuda",generator=torch.Generator(device="cuda").manual_seed(756013))/544**.5
    folder=base/"readouts";folder.mkdir(exist_ok=True);spec={};cal={}
    for seed in SEEDS:
        for a in ARMS:
            m=load(root,a,seed);receipt={}
            for h in (4,8):
                x,y=source(ds,m,"train",h,R);v,q=source(ds,m,"validation",h,R);t=torch.eye(7,device=x.device)[None].expand(len(x),-1,-1);targets=torch.cat([t,y],-1)
                options=[]
                for l in (.003,.03,.3,3.):
                    fit=ridge(x,targets,l);val=metrics(predict(v,fit),q).mean(0);score=float(val[1]+.5*val[2]+10*(1-val[0]));options.append((score,l,fit,val.tolist()))
                i=min(range(len(options)),key=lambda j:options[j][0]);tag=f"{a}_{seed}_{h}";spec[tag]={k:q.cpu() for k,q in options[i][2].items()};receipt[str(h)]=[dict(l=o[1],objective=o[0],metrics=o[3],chosen=(j==i)) for j,o in enumerate(options)]
            cal[f"{a}_{seed}"]=receipt
    out=folder/"heads.pt";torch.save(dict(readouts=spec,R=R.cpu()),out);write(folder/"source_lock.json",dict(choices=cal,readout=digest(out),frozen=digest(base/"frozen.json"),code=digest(Path(__file__))))
    wait(base/"cells.json");cases=json.loads((base/"protocol.json").read_text())["cases"];test=[]
    for c in cases:
        with np.load(root/"product_cells"/(c["key"]+".npz")) as d:test.append({k:d[k] for k in d.files})
    result={}
    for a in ARMS:
        for s in SEEDS:
            m=load(root,a,s)
            for h in (4,8):
                cfg={k:x.cuda() for k,x in spec[f"{a}_{s}_{h}"].items()}
                for mode in ("clean","shifted","no_commands","known_command","held_image_known"):
                    sc=[];outp=[];qq=[]
                    for j in range(0,len(test),6):
                        b=fresh_batch(test[j:j+6],h,mode);x,q=featurize(m,b,R);pr=predict(x,cfg);sc.append(metrics(pr,q).cpu().numpy());outp.append(pr.half().cpu().numpy());qq.append(q.cpu().numpy())
                    k=f"{a}_{s}_{h}_{mode}";result[k]=np.concatenate(sc)
                    if mode=="clean":result[k+"_pred"]=np.concatenate(outp);result[f"truth_{h}"]=np.concatenate(qq)
    records=base/"independent_outcomes.npz";np.savez_compressed(records,**result);write(base/"complete.json",dict(cases=cases,sha=digest(records),class_order="7 original command classes only; novel combined commands assessed exclusively with physical metric",metrics=["cardinal accuracy","cardinal hand mm","cardinal jaw mm","novel combined hand mm","novel combined jaw mm"],source=digest(folder/"source_lock.json")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["cache","audit"]);a=p.parse_args();torch.set_num_threads(1);(cache if a.mode=="cache" else audit)(a.root)
