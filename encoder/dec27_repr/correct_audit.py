"""Evaluate original and corrected policies with a common self-applied-command interface."""
import json
from pathlib import Path
import numpy as np
import torch
from fit import ROOT,Policy,Bank,tensor,macro
from correct import ARMS,DEST,eval_full,sequence


def main():
    assert (DEST/'lock.json').exists()
    splits=json.loads((ROOT/'design.json').read_text())['splits'];b=Bank(splits['unseen'])
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    out=DEST/'original_self_fed';out.mkdir(exist_ok=True)
    for seed in [11,22,33]:
        for src,mode in ARMS:
            p=ROOT/'models'/f'{src}_{mode}_128_{seed}.pt';ck=torch.load(p,map_location='cuda',weights_only=True)
            net=Policy(mode,128).cuda().eval();net.load_state_dict(ck['weights'])
            rows,err=eval_full(net,b,src,ck['norm'],text,'own_previous')
            (out/(p.stem+'.json')).write_text(json.dumps(dict(macro=macro(rows),rows=rows,stream_parity_max=err)))
    (DEST/'audit.complete').write_text('ok')

if __name__=='__main__':torch.set_float32_matmul_precision('highest');torch.set_num_threads(2);main()

