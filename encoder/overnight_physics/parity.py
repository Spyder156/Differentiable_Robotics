"""Check no future or hidden robot input can affect a causal visual state."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from motion import Motion, Heads, Stream, METHODS, HISTORY
from data import Dataset
from fit import all_losses
from streams import write


def run(root):
    torch.manual_seed(123);torch.set_num_threads(1);ds=Dataset(root,False)
    e,t=ds.sample_indices(np.random.default_rng(667),"train",8)
    b=ds.batch(e,t);receipt={}
    for method in METHODS:
        m=Motion(method).cuda().eval();head=Heads().cuda()
        loss,_=all_losses(ds,m,head,b,method,True)
        loss.backward()
        x=b["x"];u=b["u"];mask=b["mask"];sec=b["sec"]
        with torch.inference_mode():
            full=m(x,u,mask,sec)
            prefix=m(x[:,:3],u[:,:3],mask[:,:3],sec[:,:3])
            error=float((full[:,:3]-prefix).abs().max())
            changed=x.clone();changed[:,3:]=17*torch.randn_like(changed[:,3:])
            nofuture=float((full[:,:3]-m(changed,u,mask,sec)[:,:3]).abs().max())
            stream=Stream(m)
            for k in range(HISTORY):
                z=stream.update(x[0,k],sec[0,k].item(),u[0,k,mask[0,k]])
            live=float((z-full[0,-1]).abs().max())
            assert max(error,nofuture,live)<.00003,(method,error,nofuture,live)
            receipt[method]=dict(prefix=error,perturbed_future=nofuture,singleton_stream=live,initial_loss=float(loss))
    write(root/"results/causality.json",receipt)
    print(json.dumps(receipt),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);run(p.parse_args().root)
