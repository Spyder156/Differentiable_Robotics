"""Direct physical-time versus same-time nuisance sensitivity on 1,008 camera windows."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from fit import TECHNIQUES,SEEDS
from streams import wait,write,digest
from servo_head import load
from motion import Heads

def represent(model,x,prev,seconds=.05):
    n,t=x.shape[:2];out=[];ix=torch.arange(t,device="cuda")
    for h in range(1,6):
        end=ix[h-1:] if h==5 else ix[h-1:h]
        ids=end[:,None]-torch.arange(h-1,-1,-1,device=x.device)[None]
        count=len(end);v=x[:,ids].reshape(-1,h,17,32)
        u=v.new_zeros(n,count,h,8,7);u[:,:,:,0]=prev[:,ids]
        mk=torch.zeros(n,count,h,8,device="cuda",dtype=torch.bool);mk[:,:,1:,0]=True
        stamp=(ids-ids[:,:1])[None].expand(n,-1,-1)*seconds
        z=model(v,u.reshape(-1,h,8,7),mk.reshape(-1,h,8),stamp.reshape(-1,h))[:,-1]
        out.append(z.reshape(n,count,17,32))
    return torch.cat(out,1)

def geometry(z):
    vel=z[:,1:]-z[:,:-1];acc=vel[:,1:]-vel[:,:-1];src=vel[:,:-1].flatten(2);end=vel[:,1:].flatten(2)
    turn=torch.nn.functional.cosine_similarity(src,end,dim=-1).clamp(-1,1).acos()*180/np.pi
    return vel,acc,turn

def reduce(z,inds=None):return z.square().mean(dim=-1).sqrt().mean(dim=-1)
def gpu(a):return torch.as_tensor(a,device="cuda").float()

@torch.inference_mode()
def run(root):
    wait(root/"results/fit_lock.json");wait(root/"optical/lock.json")
    base=root/"results/optical_windows";base.mkdir(exist_ok=True);old=json.loads((root/"core/previous_split.json").read_text());src=set(old["source_ids"])
    registry={}
    for s in SEEDS:
        for arm in TECHNIQUES:
            tag=f"{arm}_{s}";file=base/(tag+".npz")
            if file.exists():continue
            m=load(root,arm,s);h=Heads().cuda().eval();ck=torch.load(root/"results/models"/(tag+".pt"),weights_only=True,map_location="cuda");h.load_state_dict(ck["heads"])
            catalog=[];allrows={};sources=[];display={}
            for t in range(40):
                with np.load(root/"optical"/f"task_{t}.npz") as d:
                    x=gpu(d["cells"]);ix=d["index"];previous=gpu(d["prev"]);q=gpu(d["q"]);next_action=gpu(d["a"])
                split=np.array(["unseen" if i[0]==2 else "calibration" if t not in src else "train" if i[0]==0 else "familiar" for i in ix])
                for j in range(0,len(ix),4):
                    subset=slice(j,j+4);clean=represent(m,x[subset,0],previous[subset]);alt=represent(m,x[subset,1],previous[subset]);lateimg=torch.cat([x[subset,0,:1].expand(-1,2,-1,-1),x[subset,0,:-2]],1);delay=represent(m,lateimg,previous[subset])
                    vel,acc,bend=geometry(clean);ana=geometry(alt)[2];cmd=next_action[subset,:,6]>=0;truth=q[subset,4:,-1]-q[subset,4:,-2]
                    train=split[subset]=="train"
                    if train.any():sources.append(clean[train,::4].flatten(-2).reshape(-1,544).cpu())
                    for k,z in [("clean",clean),("one_pixel",alt),("two_tick_delay",delay)]:
                        a,ev=h.current(z[:,4:]);sw=(next_action[subset,:,6]>=0)!=(previous[subset,4:,6]>=0)
                        # Native sign accuracy throughout as well as exact switch ticks, without padding counts.
                        err=(a[:,:,6]>=0)!=cmd
                        stats=torch.stack([err.float().mean(1),(err&sw).sum(1),sw.sum(1),((a[:,:,6]-h.current(clean[:,4:])[0][:,:,6]).abs()).mean(1)],1)
                        allrows.setdefault(k,[]).append(stats.cpu().numpy())
                    signal=reduce(vel);noise=reduce(alt-clean);ja=reduce(vel[:,:,0:1]);pn=reduce((alt-clean)[:,:,1:]);jitter=reduce((alt-clean)[:,:,0:1]);pa=reduce(vel[:,:,1:])
                    physical=(q[subset,1:,:3]-q[subset,:-1,:3]).norm(dim=-1)*1000
                    allrows.setdefault("optics",[]).append(torch.stack([signal.mean(1),noise.mean(1),ja.mean(1),jitter.mean(1),pa.mean(1),pn.mean(1),bend.mean(1),ana.mean(1),physical.mean(1)],1).cpu().numpy())
                    for k,(sp,i) in enumerate(zip(split[subset],ix[subset])):
                        key=f"task{t}_ep{int(i[2])}_t{int(i[3])}";catalog.append(dict(key=key,task=t,part=sp,row=i.tolist()))
                        if sp=="unseen" and t not in display:display[t]=(key,clean[k].flatten(-2).cpu(),alt[k].flatten(-2).cpu(),bend[k].cpu().numpy())
            allrows={k:np.concatenate(v) for k,v in allrows.items()}
            pca=torch.cat(sources);mu=pca.mean(0);C=(pca-mu).T@(pca-mu);eig,W=torch.linalg.eigh(C);W=W[:,-3:].flip(1);ev=eig.clamp_min(0);freq=ev/ev.sum();effective=float((-(freq*freq.clamp_min(1e-12).log()).sum()).exp())
            for t,(key,cl,al,turn) in display.items():
                allrows[key+"_clean_pca"]=(cl-mu).numpy()@W.numpy();allrows[key+"_jitter_pca"]=(al-mu).numpy()@W.numpy();allrows[key+"_turn_degrees"]=turn
            allrows["source_variance"]=eig.flip(0).numpy()/max(1,len(pca)-1);np.savez_compressed(file,**allrows)
            write(base/(tag+".json"),dict(rows=catalog,source_linear_rank=effective,display=[v[0] for v in display.values()],sha=digest(file),axes="Top three source-only covariance eigenvectors, independently fit for each visual model; coordinates across models can rotate or reflect.",columns="clean/one_pixel/two_tick_delay: sign error, wrong at true switch, true switches, mean logit drift. optics: full physical one-tick RMS, same-time 1px RMS, scene physical, scene jitter, patch physical, patch jitter, mean clean turn deg, jitter turn deg, hand travel mm."))
            print("paired jitter windows",tag,flush=True)
    write(base/"complete.json",dict(files={f"{m}_{s}":digest(base/f"{m}_{s}.npz") for m in TECHNIQUES for s in SEEDS}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
