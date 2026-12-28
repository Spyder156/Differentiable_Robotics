"""Check prefix invariance on a saved real trajectory and compare labels and modalities across study folds."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from core import Dataset,Policy,sha,write
from metrics import detect

@torch.inference_mode()
def run(root):
    ds=Dataset(root);torch.set_num_threads(1)
    row=ds.splits['validation'][0];r=ds.rows[row['id']];ix=torch.arange(r['off'],r['off']+48,device='cuda')[None];t=torch.tensor([row['task']],device='cuda')
    report={};torch.manual_seed(1307)
    for fold in [root,root/'familiar']:
        while not (fold/'fit_lock.json').is_file():time.sleep(3)
        lock=json.loads((fold/'fit_lock.json').read_text())
        out={}
        for n,h in lock['checkpoints'].items():
            p=fold/'models'/(n+'.pt');assert sha(p)==h
            mo,mode,seed=n.split('_');m=Policy(mo=='proprio').cuda().eval();m.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'))
            x=ds.input(ix,t,mode);orig=m(*x);a,b,q,l=[u.clone() for u in x]
            a[:,25:]=torch.randn_like(a[:,25:]);b[:,25:]=torch.randn_like(b[:,25:]);q[:,25:]=torch.randn_like(q[:,25:])
            after=m(a,b,q,l);delta=max(float((v[:,:25]-w[:,:25]).abs().max()) for v,w in zip(orig[:4],after[:4]));assert delta<=1e-6,(n,delta)
            th=lock['configuration'][n]['threshold'];p1=orig[2][0].softmax(-1).cpu().numpy();p2=after[2][0].softmax(-1).cpu().numpy()
            assert [k for k in detect(p1,th) if k[0]<25]==[k for k in detect(p2,th) if k[0]<25]
            out[n]=delta
        report[fold.name]=dict(checked=len(out),max_prior_error=max(out.values()),source_episode=row['id'],first_corrupt_index=25,weights=out)
    write(root/'causality.json',report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
