"""Seal identical motor and held-color readouts for nuisance subspaces and controls."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import torch
from prepare import DATA,protocol
from readouts import fit_motor,fit_identity,load_twin,words
from state_readout import load_projected,calibrate_pca,reduced
from state_train import file_hash
from metric_train import NAMES,MetricSource,TokenPCA


def run(previous,root):
    lock=json.loads((root/'freeze.json').read_text());assert all(file_hash(root/k)==v for k,v in lock['files'].items());out=root/'probes';out.mkdir(exist_ok=True);torch.set_float32_matmul_precision('high');pj=TokenPCA(root/'compression.pt');split,_=protocol(previous);train=load_projected(split['train'],pj);val=load_projected(split['validation'],pj);lang=words();t0=load_twin('train');v0=load_twin('validation')
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:am,sd=[torch.from_numpy(f[k]).cuda() for k in ('a_mean','a_std')]
    files={}
    for name in NAMES:
        src=MetricSource(root,name,pj);dest=out/f'{name}.pt'
        if not dest.exists():
            pca=calibrate_pca(train,src);error,step,model=fit_motor(reduced(train,src,pca),reduced(val,src,pca),lang,am,sd);ident=fit_identity(src,t0,v0);temp=dest.with_suffix('.part');torch.save(dict(pca={k:v.cpu() for k,v in pca.items()},model=model,identity=ident,validation_mae=error,motor_step=step,am=am.cpu(),sd=sd.cpu()),temp);temp.replace(dest);print('probe',name,error,flush=True)
        files[name]=file_hash(dest)
    tmp=root/'probe_freeze.tmp';tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),encoder_freeze=file_hash(root/'freeze.json'),weights=files,old_set='The same held-out task identities and physical scenes were previously characterized. Hyperparameters were selected with source inputs only.'),indent=2));tmp.replace(root/'probe_freeze.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
