"""Test whether native-scale curvature is a useful motor-training bias at fixed deployment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from metric_model import MetricMotor,scales
from metric_train import SensorBank
from model import CONTEXT,TICKS
from train import freeze,objective,source_stats


def registered(root):
    names=json.loads((root/'instruction_map.json').read_text())
    cases=[dict(suite=s,task=t,init=i) for i in (14,39) for s in ('object','spatial','goal') for t in range(10) if t not in (2,7)]
    withheld=[names[f'{s}_{i}']['global_id'] for s in ('object','spatial','goal') for i in (1,4)]
    plan=dict(cases=cases,discovery='On six previously measured familiar task IDs plus two long tasks, fixing the execution schedule gave 21/48 vs 10/48 for native-metric vs whitened-metric trained motors. This independent confirmation was planned after observing that result.',
        old_seeds=[11,22,33],new_seeds=[44,55],kinds=['native','whitened','fixed'],metric='Same whitened features reach the motor in all three fits. At training, optionally compute geometric cut probabilities in the original retained PCA metric or the whitened one. Native online here always uses exactly four equally spaced high-level calls per 32 commands. The fixed-trained reference uses the same architecture and data.',
        method='Replicate on all 24 remaining familiar native instruction IDs, two fresh starts each. Primary contrast is absolute task-clustered solve difference for original matched checkpoints, then repeat on two completely new matched fit seeds. Separate fixed-trained reference tests whether the recovered metric actually outperforms ordinary fixed-horizon motor training.',
        heldout='Additionally fit seeds 44/55 without any motor or timing demonstrations for two tasks in each of the three source suites (six tasks total). Evaluate those six separately. The upstream frozen INERTIA and PCA can have seen images of these tasks. This is policy-supervision transfer conditional on that common camera.',
        exclude_global_ids=withheld,exclude_texts=[v['language'] for v in names.values() if v['global_id'] in withheld],steps=6000,
        repeated='Seed replicates reuse identical physical initializations and must not be counted as independent native scenes. Report paired-only wins/losses per instruction, full per-seed rates, and 12,000 task-cluster resamples. No criterion for modifying or trading off the competing models on test.')
    freeze(root/'protocol.json',plan);return plan


def fit(root,base,text_path):
    plan=registered(root);splits=json.loads((base/'design.json').read_text())['splits'];out=root/'models';out.mkdir(exist_ok=True)
    with np.load(text_path) as f:
        words=torch.as_tensor(f['tokens'],device='cuda',dtype=torch.float32);mask=torch.as_tensor(f['mask'],device='cuda').bool()
        text=(words*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
    for scope in ('new','withheld'):
        rows=[r for r in splits['train'] if scope=='new' or r['task'] not in plan['exclude_global_ids']]
        tr=SensorBank(base,rows,'inertia');stats=source_stats(tr);scale=scales(base/'projections.npz','inertia')
        for seed in plan['new_seeds']:
            for kind in plan['kinds']:
                key=f'{scope}_{kind}_{seed}';receipt=out/(key+'.json');path=out/(key+'.pt')
                if receipt.exists():continue
                rng=np.random.default_rng(seed+918);torch.manual_seed(seed)
                m=MetricMotor(text.size(-1),scale).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.005)
                for step in range(1,plan['steps']+1):
                    ids=rng.integers(len(rows),size=48);off=(rng.random(len(rows))*(tr.size[ids]-CONTEXT-TICKS+1)).astype(int)
                    x,q,p,g,y=tr.read(ids,off,stats,text)
                    u,h,_=m.outputs(x,q,p,g,kind);loss=objective(m,u,h,y,kind,.025)
                    if not torch.isfinite(loss):raise ValueError(key)
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
                tmp=path.with_suffix('.partial');torch.save(dict(weights=m.state_dict(),kind=kind,seed=seed,source='inertia',stats=stats,lang_dim=text.size(-1)),tmp);tmp.replace(path)
                rec=dict(scope=scope,seed=seed,kind=kind,weights=sha256(path.read_bytes()).hexdigest(),train_episodes=len(rows),train_instruction_ids=sorted({r['task'] for r in rows}),steps=step,final_loss=float(loss.detach()))
                tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(rec,indent=1));tmp.replace(receipt)
                print(key,len(rows),rec['final_loss'],flush=True)
        del tr
    (root/'fits.complete').write_text('12 new fits')


def native(root,base,server,shard):
    from metric_native import Camera,MetricRunner
    from native import test
    from native_anchor import AnchorAssets
    from sim_client import Sim
    from straight_runtime import VisualStream
    spec=registered(root);asset=Camera(AnchorAssets(load_vision=False),'inertia');proj=VisualStream(None,base/'projections.npz',source='inertia')
    sim=Sim(port=21822+shard,server=str(server),log=str(root/f'sim_{shard}.log'))
    try:
        for scope in ('old','new','withheld'):
            trials=root/scope;trials.mkdir(exist_ok=True)
            seedlist=spec['old_seeds'] if scope=='old' else spec['new_seeds']
            for seed in seedlist:
                for kind in spec['kinds']:
                    p=root/'models'/(f'inertia_{kind}_{seed}.pt' if scope=='old' else f'{scope}_{kind}_{seed}.pt')
                    while not p.is_file():time.sleep(10)
                    ck=torch.load(p,map_location='cuda',weights_only=True)
                    m=MetricMotor(ck['lang_dim'],scales(base/'projections.npz','inertia')).cuda().eval();m.load_state_dict(ck['weights'])
                    for i,r in enumerate(spec['cases']):
                        if i%2!=shard or (scope=='withheld' and r['task'] not in (1,4)):continue
                        test(sim,r,trials,'fixed',kind,seed,m,ck['stats'],asset,proj,MetricRunner)
    finally:sim.close()
    (root/f'native_{shard}.complete').write_text('verified paired execution')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','fit','native']);p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('source',type=Path);p.add_argument('--shard',type=int,default=0)
    a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high' if a.phase=='fit' else 'highest')
    if a.phase=='register':registered(a.root)
    elif a.phase=='fit':fit(a.root,a.base,a.source)
    else:native(a.root,a.base,a.source,a.shard)
