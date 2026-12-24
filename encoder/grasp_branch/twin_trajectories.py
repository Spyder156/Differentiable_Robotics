"""Export training-fitted PC projections and exact ensemble turn curves for display."""
import argparse
import json
from pathlib import Path

import torch

from data import load_history,make_batch,read_manifest
from policy import geometric_turn
from score import BranchScorer


@torch.inference_mode()
def states(rows,root,scorer,model):
    histories=[load_history(r,root,root/'tracks','relation') for r in rows]
    goals=[scorer.meta['goals'].index(r['instruction']) for r in rows]
    batch=make_batch(histories,scorer.transform,goals)
    saved=[]
    handle=model.state.register_forward_hook(lambda m,x,out:saved.append(out))
    try:model(**batch)
    finally:handle.remove()
    return saved[0]


@torch.inference_mode()
def main(root):
    train=read_manifest(root/'train.jsonl');test=read_manifest(root/'test.jsonl')
    paths=sorted(set(r['path'] for r in test))[:4]
    rows=sorted([r for r in test if r['path'] in paths],key=lambda r:r['id'])
    out=dict(selection='first four physical test paths in lexicographic order; both goals shown',
             projection='each model uses one PCA fitted to its seed-11 training states; both goals share axes',
             turn='three-seed mean fixed multi-lag turn readout; computed at every observed prefix',models={})
    for name in ('relation_geometry_both','relation_detached_both'):
        scorer=BranchScorer(root/'models'/f'{name}.pt');model=scorer.models[0]
        train_states=torch.cat([states(train[i:i+32],root,scorer,model).flatten(0,1) for i in range(0,len(train),32)])
        center=train_states.mean(0);svd=torch.linalg.svd(train_states-center,full_matrices=False)
        basis=svd.Vh[:3].T;fractions=(svd.S.square()/svd.S.square().sum())[:3]
        seed_states=[states(rows,root,scorer,m) for m in scorer.models]
        xyz=(seed_states[0]-center)@basis;curves=[]
        for n in range(1,xyz.shape[1]+1):
            lens=torch.full((len(rows),),n,device=xyz.device)
            curves.append(torch.stack([geometric_turn(h[:,:n],lens) for h in seed_states]).mean(0))
        scores=torch.stack(curves,1)
        out['models'][name]=dict(variance_fraction=fractions.tolist(),episodes=[dict(id=r['id'],path=r['path'],instruction=r['instruction'],
                xyz=xyz[i].cpu().numpy().round(5).tolist(),turn=scores[i].tolist(),final_score=float(scores[i,-1])) for i,r in enumerate(rows)])
    dest=root/'trajectory_display.json';tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
