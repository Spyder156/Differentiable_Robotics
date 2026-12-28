"""One causal decision per real control tick. Score the sign and timing of demonstrator gripper switches."""
import json,argparse
from pathlib import Path
import numpy as np
import torch
from fit import TECHNIQUES,SEEDS
from data import Dataset
from motion import Heads
from servo_head import load
from streams import digest,write,wait

THRESHOLDS=np.r_[np.linspace(.02,.18,9),np.linspace(.20,.65,10)]
MODES=("clean","no_commands","held_image")
@torch.inference_mode()
def events(ds,model,head,episode,mode):
    n=ds.length[episode];start=ds.start[episode]
    rgb=ds.a["inertia"][start:start+n].float()
    if mode=="held_image":rgb=rgb[:1].expand_as(rgb)
    actions=ds.a["a"][start:start+n];signal=(actions[:,-1]>=0).cpu().numpy()
    truth=np.where(signal[1:]!=signal[:-1],np.where(signal[1:],1,2),0).astype("uint8")
    # First tick has no observable previous command within this episode.
    result=[];armerr=[];ticks=torch.arange(n,device="cuda")
    for h in range(1,min(5,n)+1):
        ends=ticks[h-1:h] if h!=5 else ticks[h-1:]
        for part in ends.split(128):
            ix=part[:,None]-torch.arange(h-1,-1,-1,device="cuda");previous=actions[(ix-1).clamp_min(0)]
            u=previous.new_zeros(len(ix),h,8,7);u[:,:,0]=previous
            mk=torch.zeros(len(ix),h,8,device="cuda",dtype=torch.bool)
            if mode!="no_commands":mk[:,1:,0]=True
            z=model(rgb[ix],u,mk,(ix-ix[:,:1])/20)[:,-1]
            a,log=head.current(z);result.append(log.softmax(-1)[:,1:]);armerr.append(((a[:,:6]*ds.asd+ds.amu)-actions[part,:6]).abs().mean(-1))
    return torch.cat(result)[1:].cpu().numpy(),truth,torch.cat(armerr)[1:].cpu().numpy()

def counts(prob,truth,threshold):
    # Predict online from threshold crossings with three-tick refractory per signed event.
    signed=prob.argmax(-1)+1;confidence=prob.max(-1);active=np.where(confidence>=threshold,signed,0)
    rises=np.where((active>0)&(active!=np.r_[0,active[:-1]]))[0]
    used={1:set(),2:set()};last={1:-1000,2:-1000};result=np.zeros((2,5),float);dt=[]
    for lab in (1,2):result[lab-1,2]=(truth==lab).sum()
    for t in rises:
        lab=int(active[t])
        if t-last[lab]<3:continue
        last[lab]=t;result[lab-1,1]+=1
        possible=[k for k in range(max(0,t-2),min(t+3,len(truth))) if truth[k]==lab and k not in used[lab]]
        if possible:
            target=min(possible,key=lambda k:(abs(k-t),k));used[lab].add(target);result[lab-1,0]+=1;result[lab-1,3]+=t-target;result[lab-1,4]+=abs(t-target)
    return result

def macro(raw):
    t=raw.sum(0);return float(np.mean(2*t[:,0]/np.maximum(1,t[:,1]+t[:,2])))

def run(root):
    wait(root/"results/fit_lock.json");ds=Dataset(root);out=root/"results/event_timing";out.mkdir(exist_ok=True)
    for seed in SEEDS:
        for arm in TECHNIQUES:
            tag=f"{arm}_{seed}"
            if (out/(tag+".json")).exists():continue
            m=load(root,arm,seed);head=Heads().cuda().eval();head.load_state_dict(torch.load(root/"results/models"/(tag+".pt"),map_location="cuda",weights_only=True)["heads"])
            calib=ds.groups["calibration"];source=[events(ds,m,head,i,"clean") for i in calib]
            vals=[macro(np.stack([counts(p,y,t) for p,y,_ in source])) for t in THRESHOLDS];ti=int(np.argmax(vals));thr=float(THRESHOLDS[ti])
            write(out/(tag+".source.json"),dict(threshold=thr,grid=THRESHOLDS.tolist(),macro_f1=vals,source=digest(root/"results/models"/(tag+".pt")),code=digest(Path(__file__))))
            arr={};allrows={}
            for part in ("calibration","familiar","unseen"):
                ids=ds.groups[part];allrows[part]=[dict(id=ds.rows[i]["id"],task=ds.rows[i]["task"]) for i in ids]
                for mode in MODES:
                    pool=source if part=="calibration" and mode=="clean" else [events(ds,m,head,i,mode) for i in ids]
                    arr[part+"_"+mode]=np.stack([counts(p,y,thr) for p,y,_ in pool])
                    arr[part+"_"+mode+"_mae"]=np.array([x.mean() for _,_,x in pool])
                    if mode=="clean":
                        arr[part+"_truth"]=np.concatenate([y for _,y,_ in pool]);arr[part+"_score"]=np.concatenate([p for p,_,_ in pool]).astype("float16");arr[part+"_lengths"]=np.array([len(y) for _,y,_ in pool])
            file=out/(tag+".npz");np.savez_compressed(file,**arr)
            write(out/(tag+".json"),dict(rows=allrows,file=digest(file),threshold=thr,scope="command switches, not observed object contact; signed true/predicted one-to-one match within two native ticks; counts TP, predictions, truths, signed and absolute timing error in ticks"))
            print("whole-episode switch timing",tag,flush=True)
    write(out/"complete.json",dict(files={f"{a}_{s}":digest(out/f"{a}_{s}.json") for a in TECHNIQUES for s in SEEDS}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
