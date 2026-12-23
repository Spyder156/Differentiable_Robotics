"""Export predicted commands for the illustrated LIBERO-10 demo on the prepared pod."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import tokenizer_train5 as base
from overlap_head import OverlapHead


@torch.inference_mode()
def export(output):
    root = Path(base.ROOT)
    ref = root/'tokenizer5/tok7_lang_fixed10'
    surface, planner, executor, head = base.Surface(), base.Policy(base.D), base.DestDecoder(), OverlapHead()
    policy = torch.load(ref/'policy.pt', weights_only=True, map_location='cpu')
    surface.load_state_dict(torch.load(ref/'model.pt', weights_only=True,map_location='cpu')['surf'])
    planner.load_state_dict(policy['pol'],strict=False)
    executor.load_state_dict(policy['dec'])
    head.load_state_dict(torch.load(root/'intent_probe/forecast/head.pt',map_location='cpu',weights_only=True))
    for m in [surface,planner,executor,head]:
        m.cuda().eval()
    def t(a):
        return torch.as_tensor(a,device='cuda')
    with np.load(root/'frozen_feats/episode_000000.npz') as e, np.load(ref/'norm.npz') as norm:
        task = int(e['task_index'])
        a=e['actions']
        x=np.concatenate([e['cls'],e['grid'].reshape(len(a),-1)],1).astype('float32')
        x=t((base.ema(x,.25)-norm['x_mean'])/norm['x_std'])[None]
        z=surface(x,torch.ones(x.shape[:2],device='cuda',dtype=torch.bool),
                  words=t(base.TEXT['tokens'][[task]]).float(),wmask=t(base.TEXT['mask'][[task]]).bool())[0]
        hist=z.new_zeros(1,(len(a)+9)//10,2*base.D)
        plans=[]
        for s in range(0,len(a),10):
            j=s//10
            move=planner(t([task]),z[:1],hist[:,:j+1])[0,-1]
            hist[0,j]=torch.cat([z[s],move])
            dest=head.destination(z[s],move)
            live=z[s:s+10]
            imm=executor(live[None],dest[None],z[s:s+1],torch.zeros(1,len(live),device='cuda',dtype=torch.bool))[0]
            seq=head.actions(live,dest.expand_as(live),imm)*t(norm['a_std'])+t(norm['a_mean'])
            plans.extend(seq[:,:,:3].cpu().tolist())
        Path(output).write_text(json.dumps(dict(episode=0,plans=plans,demonstrated=a[:,:3].tolist()),allow_nan=False))


if __name__=='__main__':
    export(sys.argv[1])
