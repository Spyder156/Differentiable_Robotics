"""Evaluate each frozen receipt once, including asynchronous arrival of larger models."""
import argparse,json,time
from pathlib import Path
import torch
from train import sha
import probes
import world_audit
import physical_readout


def frozen(root):
    for directory,family in [('guarded/models','guard'),('transport/models','transport'),('fixed_world/models','fixed'),('models','mild'),('pixel/models','pixel')]:
        for receipt in sorted((root/directory).glob('*.json')):
            path=receipt.with_suffix('.pt');m=json.loads(receipt.read_text())
            if not path.exists() or sha(path)!=m['sha256']:raise ValueError(receipt)
            yield family+'_'+path.stem,path,family


def run(root,data):
    idle=0
    while idle<360:
        pending=0
        for key,path,family in frozen(root):
            if not (root/'assay'/f'{key}.json').exists() and (root/'assay_cache/complete.json').exists():
                physical_readout.run(root,key,path);pending+=1
            if family!='pixel' and not (root/'world_audit'/f'{key}.json').exists():
                world_audit.run(root,data,key,path);pending+=1
            if family in ('mild','guard','transport') and path.stem.startswith('large') and not (root/'probes'/f'{key}.json').exists():
                probes.run(root,data,key,path);pending+=1
        if (root/'evaluations.stop').exists():break
        if not pending:idle+=1;time.sleep(30)
        else:idle=0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.data)

