"""Verify factual predictions are independent of the supplied goal and equivariant to candidate order."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from counterfactual_fit import encode
from straight_model import World
from train import atomic,sha


@torch.inference_mode()
def run(root,base):
    p=sorted((root/'features').glob('train_*.npz'))[0]
    with np.load(p) as f:
        arr=[torch.as_tensor(f[k],device='cuda').float()[None] for k in ['hist','future','history_actions','actions']]
    h,g,a,c=arr;perm=torch.tensor([6,4,1,3,2,0,5],device='cuda');records=[]
    for path in sorted((root/'models').glob('*.pt')):
        ck=torch.load(path,weights_only=True,map_location='cuda');net=World().cuda().eval();net.load_state_dict(ck['world']);norm=ck['action_norm']
        _,goal,pred=encode(net,h,g,a,c,norm);_,_,wronggoal=encode(net,h,g[:,perm]*0,a,c,norm)
        _,_,rearranged=encode(net,h,g,a,c[:,perm],norm)
        same=float((wronggoal-pred).abs().max());order=float((rearranged-pred[:,perm]).abs().max())
        if same>1e-6 or order>1e-5:raise ValueError((path,same,order))
        cent=pred[:,:,-1].flatten(2);spread=float(torch.pdist(cent[0]).mean())
        goal_dist=torch.cdist(cent,goal[:,:,-1].flatten(2))
        repeated=cent[:,:1].expand(-1,7,-1);blind=torch.cdist(repeated,goal[:,:,-1].flatten(2)).argmin(1)
        records.append(dict(checkpoint=path.stem,sha=sha(path),changed_future_max_error=same,permuted_commands_max_error=order,mean_predicted_pairwise_endpoint_distance=spread,constant_command_blind_choices=blind[0].tolist(),example_cost=goal_dist[0].cpu().tolist()))
    atomic(root/'integrity.json',dict(source_path=p.name,records=records))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);a=p.parse_args();run(a.root,a.base)

