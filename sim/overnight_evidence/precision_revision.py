"""Distinguish genuine retrospective revision from reduced-precision batching differences."""
import json
import numpy as np
import torch
from bank import R
from packed_bank import Bank
from observer import Observer
from train import savejson

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    result={}
    for split in ("newlayout","newtask"):
        bank=Bank(split,"cuda");result[split]={}
        for mode in ("causal_all","last_all","prefix_all"):
            result[split][mode]={}
            for seed in (11,22,33):
                model=Observer(mode).cuda().eval();model.load_state_dict(torch.load(R/"models"/(mode+"_s"+str(seed)+".pt"),weights_only=True,map_location="cpu")["state"])
                de=[];mx=[];prob=[]
                for i in range(0,bank.N,48):
                    js=np.arange(i,min(bank.N,i+48));end=bank.time(js,"decision");close=bank.time(js,"ref_close");args,_=bank.batch(js,end)
                    # Exactly the same tensor layout, prefix data and anchor position. Only availability of extra observed keys changes.
                    old=torch.as_tensor(np.minimum(close,end),device="cuda")
                    a=model(*args[:5],old,old,keep=True);b=model(*args[:5],args[5],old,keep=True)
                    delta=a[3]-b[3];de.extend(delta.norm(dim=1).cpu().numpy());mx.extend(delta.abs().amax(1).cpu().numpy())
                    prob.extend((a[1][:,0].sigmoid()-b[1][:,0].sigmoid()).abs().cpu().numpy())
                result[split][mode][str(seed)]=dict(n=len(de),max_coordinate=float(np.max(mx)),median_l2=float(np.median(de)),p99_l2=float(np.quantile(de,.99)),max_probability=float(np.max(prob)))
                if mode!="prefix_all":assert np.max(mx)<3e-5,(mode,split,seed,np.max(mx))
    savejson(R/"revision_precision.json",result)
if __name__=="__main__":main()
