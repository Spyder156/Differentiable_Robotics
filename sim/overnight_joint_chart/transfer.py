"""Same-weights removal of the visual chart on frozen expert observation histories."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from chart import ChartActor
from data import Bank
from protocol import sha


def freeze(root):
    receipt=dict(primary=sha(root/'strong_protocol.json'),code=sha(Path(__file__)),
        cohort="All 131 familiar motor-validation and 379 motor-excluded LIBERO-10 demonstrations. One midpoint observation per episode. Offline diagnostic added during training, before reading these chart outputs or new simulator outcomes.",
        design="Compare complete chart with same network receiving original coordinates. On exactly the same recorded expert history, measure pure visual turn, contextual turn, calibrated refresh probability, native ten-command arm MAE and gripper mismatch. No further fitting/model choice. Aggregate episodes within task, across 3 trained seeds, then tasks evenly. Target motor controls only score the outputs.")
    path=root/'transfer_protocol.json'
    if path.exists():assert json.loads(path.read_text())==receipt
    else:path.write_text(json.dumps(receipt,indent=2))


def bend(z):
    d=F.normalize(z[:,1:]-z[:,:-1],dim=-1)
    return .5*(d[:,-1]-d[:,-2]).norm(dim=-1)


@torch.inference_mode()
def run(root):
    freeze(root);torch.set_num_threads(2);bank=Bank(root,('validation','unseen'));results={}
    for split,episodes in bank.episodes.items():
        idx=torch.tensor([offset+n//2 for _,_,offset,n in episodes],device='cuda')
        task=np.array([task for _,task,_,_ in episodes])
        for rule in ('turn','direct'):
            variants=[]
            for seed in (11,22,33):
                actor=ChartActor(rule).cuda().eval();pt=root/'strong_models'/f'{rule}_{seed}.pt'
                ck=torch.load(pt,map_location='cpu',weights_only=True);actor.load_state_dict(ck['state'])
                layers=(actor.chart,nn.Identity());conditions=[]
                for module in layers:
                    actor.chart=module;blocks=[]
                    for ix in idx.split(48):
                        x,truth,*_=bank.batch(ix,12,20);y=truth[:,:10]
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            memory,path=actor.observe(*x);score,curv=actor.hazard(memory,path)
                            commands=actor.native(actor.plan(memory)[0].float())[:,:10]
                        visual=module((x[0]-actor.vm)/actor.vs)
                        v=torch.stack([bend(visual),curv,(score.float()+ck['selected']['offset']).sigmoid(),
                             (commands[:,:,:6]-y[:,:,:6]).abs().mean((1,2)),(commands[:,:,6]!=y[:,:,6]).float().mean(1)],1)
                        blocks.append(v.cpu().numpy())
                    conditions.append(np.concatenate(blocks))
                variants.append(np.stack(conditions))
            aggregated=np.mean(variants,axis=0)
            group=np.stack([aggregated[:,task==g].mean(1) for g in sorted(set(task))])
            diff=group[:,0]-group[:,1];ind=np.random.default_rng(814).integers(len(diff),size=(10000,len(diff)))
            results[split+'_'+rule]=dict(episodes=len(task),tasks=len(group),full=group[:,0].mean(0).tolist(),
                identity=group[:,1].mean(0).tolist(),delta=diff.mean(0).tolist(),
                paired_task_ci=np.quantile(diff[ind].mean(1),[.025,.975],axis=0).tolist())
    (root/'transfer_results.json').write_text(json.dumps(dict(protocol=sha(root/'transfer_protocol.json'),
        columns=['unmixed_visual_bend','enriched_bend','conditional_refresh_probability','native_arm_MAE','gripper_mismatch'],
        results=results),indent=2))


if __name__=='__main__':
    (freeze if sys.argv[2]=='register' else run)(Path(sys.argv[1]))
