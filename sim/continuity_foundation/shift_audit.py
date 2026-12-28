"""Compare the locked clock's threshold and geometry across unseen and selected histories."""
import json
from pathlib import Path

import numpy as np
import torch
from path_model import SEEDS,load_data,sha
from reader import VisualClock

def audit(folder,datafile):
    data=load_data(datafile)
    x=torch.from_numpy(data['x']).float()
    ctx=torch.from_numpy(data['context']).float()
    lock=json.loads((folder/'fit_lock.json').read_text())
    variant={'adaptive_geometry':('adaptive','geometry'),'ema_geometry':('ema','geometry'),
             'raw_geometry':('raw','geometry'),'trained_direct':('adaptive','direct')}
    stages={'selected':x,'one_control_earlier_held_plan':torch.cat([x[:,:1],x[:,:-1]],1)}
    rows={}
    with torch.inference_mode():
        for mode,(style,kind) in variant.items():
            nets=[]
            for seed,digest in zip(SEEDS,lock['models'][mode]):
                path=folder/'models'/mode/f'full_{kind}_{seed}_ordered1.pt'
                assert sha(path)==digest
                ck=torch.load(path,weights_only=True);net=VisualClock(len(ck['cm']),style);net.load_state_dict(ck['weights']);nets.append((net.eval(),ck))
            threshold=lock['threshold'][mode];group={}
            for stage,hist in stages.items():
                scores=[];turns=[]
                for net,ck in nets:
                    score,_,turn=net(((hist-ck['mu'])/ck['sd']).clamp(-12,12),((ctx-ck['cm'])/ck['cs']).clamp(-12,12),kind)
                    scores.append(score.numpy());turns.append(turn.numpy())
                score=np.mean(scores,axis=0);turn=np.mean(turns,axis=0)
                for split in ['train','val','test']:
                    for intervention in ['s0','s1']:
                        yes=(data['split']==split)&data['eligible']&np.char.endswith(data['key'],intervention)
                        group[f'{stage}_{split}_{intervention}']=dict(n=int(yes.sum()),early=int((score[yes]>threshold).sum()),
                            score=np.quantile(score[yes],[0,.5,1]).tolist(),turn=np.quantile(turn[yes],[0,.5,1]).tolist())
            for cond in ['clean','shift']:
                score=[];turn=[]
                for f in sorted((folder/'live').glob('*_'+cond+'_'+mode+'.npz')):
                    with np.load(f) as z:score.extend(z['score']);turn.extend(z['turn'])
                group['deployed_'+cond]=dict(n=len(score),early=int((np.array(score)>threshold).sum()),score=np.quantile(score,[0,.5,1]).tolist(),turn=np.quantile(turn,[0,.5,1]).tolist())
            rows[mode]=dict(threshold=threshold,groups=group)
    out=dict(fit_source=sha(folder/'fit_lock.json'),features=sha(datafile),models=rows,scope='Frozen reader on historical physical fork windows. The preceding-control comparison keeps the issued plan and oldest frame padding fixed. Sham still invokes the simulator object refresh. Each pair shares its physical history before the final observation. Deployment uses complete native episodes.')
    (folder/'score_shift.json').write_text(json.dumps(out,indent=2))
    for name,r in rows['adaptive_geometry']['groups'].items():
        print(name,r['early'],r['n'],round(r['turn'][1],3))


if __name__=='__main__':
    import sys
    torch.set_num_threads(2);audit(*map(Path,sys.argv[1:]))
