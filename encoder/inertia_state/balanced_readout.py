"""Allocate exactly half of the 64 motor-probe inputs to each learned state component."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from prepare import DATA,protocol
from readouts import fit_motor,words
from state_readout import StateSource,load_projected,reduced
from state_train import Projector,file_hash
from state_model import WIDTH


def run(previous,root):
    torch.set_float32_matmul_precision('high');folder=root/'balanced';folder.mkdir(exist_ok=True);frozen=json.loads((root/'probe_freeze.json').read_text());projector=Projector(root/'projection.pt');splits,_=protocol(previous);tr=load_projected(splits['train'],projector);va=load_projected(splits['validation'],projector);lang=words()
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:am,asd=[torch.from_numpy(f[k]).cuda() for k in ('a_mean','a_std')]
    weights={}
    for seed in (11,22,33):
        path=folder/f's{seed}.pt';name=f'joint_s{seed}';src=StateSource(root,name,projector)
        if not path.exists():
            ps=[]
            for part in ('posterior','innovation'):
                tag=f'{part}_s{seed}';original=root/'probes'/f'{tag}.pt'
                assert file_hash(original)==frozen['weights'][tag];ps.append(torch.load(original,weights_only=True,map_location='cuda')['pca'])
            # The joint output multiplies its innovation block by 0.28. Undo its scale separately for the readout.
            mean=torch.cat((ps[0]['mean'],.28*ps[1]['mean']));V=torch.block_diag(ps[0]['basis'][:,:32],ps[1]['basis'][:,:32]);std=torch.cat((ps[0]['std'][:32],.28*ps[1]['std'][:32]));pca=dict(mean=mean,basis=V,std=std)
            error,step,model=fit_motor(reduced(tr,src,pca),reduced(va,src,pca),lang,am,asd);torch.save(dict(pca={k:v.cpu() for k,v in pca.items()},am=am.cpu(),sd=asd.cpu(),model=model,motor_step=step,validation_mae=error),path)
            print('balanced probe',seed,step,error,flush=True)
        weights[str(seed)]=file_hash(path)
    (folder/'freeze.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),probe_freeze=file_hash(root/'probe_freeze.json'),weights=weights,split='32 posterior PCs and 32 innovation PCs; all axes fit on source only'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
