"""Exact seed-11 predecision planes and scores on each physical two-goal prefix."""
from pathlib import Path
import sys,time,json
import numpy as np
import torch
from native_anchor import AnchorAssets
import prospective_eval as pe
import goal_query
root=Path(sys.argv[1]);out=root/'prospective';folder=out/'prefixes'
while len([p for p in folder.glob('*.npz') if not p.stem.endswith('_terminal')])<96 or not (root/'standalone/freeze.json').exists():time.sleep(3)
paths=sorted(p for p in folder.glob('*.npz')if not p.stem.endswith('_terminal'))
assets=AnchorAssets()
with np.load('/dev/shm/dec27_repr/projections.npz') as f:proj=[torch.as_tensor(f[k],device='cuda')for k in ['mu0','basis0','mu1','basis1']]
x,ids=pe.new_inputs(paths,assets,proj)
arrays=dict(prefix_id=[p.stem for p in paths],goal_order=['white','red'],native_ticks=np.arange(47,78,2),score_ticks=np.arange(55,78,2))
for k in ['proprio','prev_action','rgb']:
    arrays[k]=np.stack([np.load(p)[k][1::2] for p in paths])
for credit,path in [('paired',root/'outcome_credit'),('standalone',root/'standalone')]:
    for mode in ['geometry','scalar']:
        ckpt=path/(('all4_' if credit=='paired' else '')+'query_'+mode+'_11.pt')
        ck=torch.load(ckpt,weights_only=True);net=goal_query.Reader(x.shape[-1],'query_'+mode).cuda();net.load_state_dict(ck['model']);net.eval()
        with torch.no_grad():score,_,plane=net((x-ck['mu'])/ck['sd'])
        # The scalar reader's plane has no supervised geometric role. Export only its score.
        key=credit+'_'+mode;arrays[key+'_score']=score.cpu().numpy().reshape(len(paths),2,-1)
        if mode=='geometry':arrays[key+'_plane']=plane.cpu().numpy().reshape(len(paths),2,-1,2)
np.savez_compressed(out/'seed11_planes.npz',**arrays)
