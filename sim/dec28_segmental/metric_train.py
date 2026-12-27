"""Disentangle preserved appearance from the metric used to read contextual curvature."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import CONTEXT,TICKS
from metric_model import MetricMotor,scales
from train import Bank,evaluate,freeze,objective,source_stats


class SensorBank(Bank):
    def __init__(self,root,rows,source):
        super().__init__(root,rows)
        if source=='inertia':
            chunks=[]
            for row in rows:
                with np.load(root/'episodes'/row['file']) as f:chunks.append(f['inertia'])
            self.x=np.concatenate(chunks)


def run(base,out,text_path,steps):
    out.mkdir(exist_ok=True,parents=True)
    design=json.loads((base/'design.json').read_text())['splits']
    protocol=dict(source='Raw DINO and original INERTIA v1c, retaining exactly the same 17 x 32 regional PCA coordinates for each camera.',
        content='All motor and context inputs use their ordinary whitened coordinates. A goal-conditioned residual learned through timing credit enriches the frame-local observation. Only the inner product for reading the enriched turn changes.',
        chart='Each native Euclidean coordinate in the kept PCA subspace equals its whitened coordinate multiplied by 1/norm(PCA projection column). Apply those exact factors to latent displacements; a single global rescaling has no effect on angle. Equivalent to a diagonal quadratic form in the whitened chart.',
        arms=['fixed','direct','whitened','native'],seeds=[11,22,33],steps=steps,window=32,chunks=4,paths=489,
        training='Same batch order and motor initialization within seed. Differentiate exact marginal action-imitation cost through all feasible causal timing paths; no hand boundary labels.',
        test='All 379 held-out demonstrations, each its own predetermined window. Evaluate each fitted motor with its own reader; force the other metric on the same underlying learned path, and force fixed-eight. Future oracle is diagnostic only.',
        inputs=sha256((base/'design.json').read_bytes()).hexdigest(),projection=sha256((base/'projections.npz').read_bytes()).hexdigest(),
        code={k:sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in ['model.py','train.py','metric_model.py','metric_train.py']})
    freeze(out/'protocol.json',protocol)
    with np.load(text_path) as f:
        words=torch.tensor(f['tokens'],device='cuda',dtype=torch.float32);mask=torch.tensor(f['mask'],device='cuda').bool()
        text=(words*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    for source in ('inertia','raw'):
        train=SensorBank(base,design['train'],source);valid=SensorBank(base,design['validation'],source);test=SensorBank(base,design['unseen'],source)
        scale=scales(base/'projections.npz',source);stats=source_stats(train)
        for seed in protocol['seeds']:
            for kind in protocol['arms']:
                name=f'{source}_{kind}_{seed}';receipt=out/(name+'.json')
                if receipt.is_file():continue
                tic=time.monotonic();torch.manual_seed(seed);rng=np.random.default_rng(seed+918)
                model=MetricMotor(text.size(-1),scale).cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.005)
                gradients=[]
                for step in range(1,steps+1):
                    ids=rng.integers(len(train.rows),size=48);offset=(rng.random(len(ids))*(train.size[ids]-CONTEXT-TICKS+1)).astype(int)
                    x,q,prev,lang,target=train.read(ids,offset,stats,text)
                    motor,g,z=model.outputs(x,q,prev,lang,kind)
                    loss=objective(model,motor,g,target,kind,.025)
                    if not torch.isfinite(loss):raise ValueError(name)
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                    if step in (1,500,steps):
                        grad=model.residual[-1].weight.grad
                        gradients.append([step,float(loss),0. if grad is None else float(grad.norm())])
                    if step%1000==0:print(name,step,float(loss.detach()),flush=True)
                v=evaluate(model,valid,stats,text,kind);t=evaluate(model,test,stats,text,kind)
                alt='whitened' if kind=='native' else 'native'
                alternate=evaluate(model,test,stats,text,alt) if kind in ('native','whitened') else None
                dest=out/(name+'.pt');tmp=dest.with_suffix('.part')
                torch.save(dict(weights=model.state_dict(),kind=kind,seed=seed,source=source,stats=stats,lang_dim=text.size(-1)),tmp);tmp.replace(dest)
                record=dict(source=source,kind=kind,seed=seed,seconds=time.monotonic()-tic,gradients=gradients,sha=sha256(dest.read_bytes()).hexdigest(),
                            validation=v,test=t,alternate=alternate)
                tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(record,allow_nan=False));tmp.replace(receipt)
                print(name,'heldout',t['macro'],flush=True)
        del train,valid,test


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('text',type=Path);p.add_argument('--steps',type=int,default=6000)
    a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.base,a.out,a.text,a.steps)
