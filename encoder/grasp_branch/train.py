"""Fit and freeze a branch-value gate or an action-utility-trained geometric readout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import TASK, cpu_transform, fit_transform, load_history, make_batch, read_manifest, training_digest
from policy import BranchPolicy, objective


def fit(args):
    rows = [r for r in read_manifest(args.manifest) if r['split']=='train']
    if not rows:
        raise ValueError('No train split rows')
    # The fitting routine has no access to calibration or test observations/outcomes.
    goals = sorted({r.get('instruction',TASK) for r in rows})
    outcomes = torch.tensor([[r['continue_success'],r['replan_success']] for r in rows],device=args.device).float()
    if not torch.logical_or(outcomes==0,outcomes==1).all():
        raise ValueError('Expected simulator binary outcomes')
    source = 'none' if args.sensors=='proprio' else args.source
    histories = [load_history(r,args.dataset,args.features,source) for r in rows]
    torch.manual_seed(1717)
    transform = fit_transform(histories,args.rank,args.device)
    inputs = make_batch(histories,transform,[goals.index(r.get('instruction',TASK)) for r in rows])
    config = dict(vision_dim=inputs['vision'].shape[-1], robot_dim=inputs['robot'].shape[-1],
                  goals=len(goals), method=args.method, sensors=args.sensors)
    seed_weights, logs = [], []
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = BranchPolicy(**config).to(args.device)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        rng = np.random.default_rng(seed)
        model.train()
        for step in range(args.steps):
            idx = rng.choice(len(rows),min(32,len(rows)),replace=False)
            mini = {k:v[idx] for k,v in inputs.items()}
            loss = objective(model,mini,outcomes[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite objective')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            score,_,aux = model(**inputs)
        seed_weights.append({k:v.detach().cpu() for k,v in model.state_dict().items()})
        logs.append(dict(seed=seed, loss=float(loss.detach()), auxiliary_error=float(aux),
                         score_min=float(score.min()),score_max=float(score.max())))
    metadata = dict(train_ids=[r['id'] for r in rows],train_groups=sorted({str(r['group']) for r in rows}),
                    manifest_digest=training_digest(rows),goals=goals,source=source,config=config,
                    steps=args.steps,seeds=args.seeds,train_summary=logs,
                    train_outcome_counts={f'{c}_{r}':int(((outcomes[:,0]==c)&(outcomes[:,1]==r)).sum()) for c in (0,1) for r in (0,1)})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.out.with_suffix('.pending')
    torch.save(dict(meta=metadata, transform=cpu_transform(transform), models=seed_weights),tmp)
    tmp.replace(args.out)
    args.out.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    print(args.out,metadata['train_outcome_counts'],logs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['raw','inertia','relation'],default='inertia')
    p.add_argument('--sensors',choices=['both','vision','proprio'],default='both')
    p.add_argument('--method',choices=['geometry','value','detached','ranked'],required=True)
    p.add_argument('--rank',type=int,default=24);p.add_argument('--steps',type=int,default=320)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--device',default='cuda')
    fit(p.parse_args())
