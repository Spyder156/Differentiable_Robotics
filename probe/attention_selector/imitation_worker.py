"""Compute recorded expert imitation benefits for the same frozen motor and four remaining controls."""
import argparse
from pathlib import Path
import numpy as np
import torch
from attention_motor import Refiner
from protocol import save,sha
from data import read
from secondary import VIEWS,train
from time_basis import artifacts,summary

EXPECTED="a40e03a42c1d15a8f01e793cb19ad450fc0ad99827b672c62bc790dce5464027"


def error(plan,target):
    proposed=plan[4:8];expert=target[4:8]
    return float(np.abs(proposed[:,:6]-expert[:,:6]).mean()+.15*np.mean((proposed[:,6]>0)!=(expert[:,6]>0)))


def pack_rows(rows):return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def run(basedir,root,device):
    motor=basedir/"goal_fit/two_11.pt";assert sha(motor)==EXPECTED
    model=Refiner.load(motor,device);source=read(basedir/"goal_fit/source.json");parity=read(root/"arrival/verified.json")
    datasets={};reports={}
    for split in ("train","validation"):
        rows=[];time=[];benefits=[];first_errors=[];second_errors=[]
        files=source[split+"_files"]
        for name,check in files.items():
            file=basedir/"data"/name;arrival=root/"arrival"/name
            assert sha(file)==check and sha(arrival)==parity["arrival_files"][name]
            _,task,eid=Path(name).stem.split("_");model.set_goal(int(task))
            with np.load(file) as z,np.load(arrival) as arrived:
                for i,t in enumerate(z["ticks"]):
                    original=z["rgb"][i];plan=z["plan"][i];target=z["actions"][i];q=z["robot"][i]
                    real5=np.concatenate([original,arrived["arrival_rgb"][i]],axis=0)
                    robot=arrived["robot"][i]
                    first,cache=model.begin(original,q,plan);second=model.finish(cache)
                    stand=model.infer(real5[-3:],robot,plan,passes=1)
                    la,lb=error(first,target),error(second,target)
                    first_errors.append(la);second_errors.append(lb);benefits.append(la-lb)
                    rows.append(dict(ids=f"{eid}_{t}",tick=int(t)+4,age=4,robot=robot,plan=first,h=stand["h"],z_obs=stand["z_obs"]))
                    time.append(artifacts(model,real5,stand["z_obs"]))
        x=pack_rows(rows);info=pack_rows(time);y=np.array(benefits)[:,None]
        assert len(y)==source[split]
        with (root/(split+"_source.npz")).open("wb") as f:
            np.savez_compressed(f,**x,**info,advantage=y,one_error=first_errors,two_error=second_errors)
        datasets[split]=(x,info,y)
        reports[split]=dict(windows=len(y),tasks=len(source[split+"_tasks"]),episodes=len(files),one_error=float(np.mean(first_errors)),two_error=float(np.mean(second_errors)),
            second_lower=int((y>0).sum()),second_higher=int((y<0).sum()),tie=int((y==0).sum()),position=summary(info))
    a,za,ya=datasets["train"];b,zb,yb=datasets["validation"]
    train(root/"models",a,b,za,zb,ya,yb,VIEWS,("extra_pass",))
    save(root/"complete.json",dict(source=sha(basedir/"goal_fit/source.json"),motor=EXPECTED,
        arrival=sha(root/"arrival/verified.json"),weights=sha(root/"models/model_lock.json"),splits=reports),True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--device",default="cuda")
    a=p.parse_args();torch.set_num_threads(1);run(a.base,a.root,a.device)
