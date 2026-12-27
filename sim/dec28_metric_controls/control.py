"""Separate the native visual metric from generic anisotropy and frozen visual timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from metric_model import MetricMotor,scales
from metric_train import SensorBank
from model import CONTEXT,TICKS
from train import freeze,objective,source_stats


def protocol(root):
    d=dict(seeds=[44,55],new_arms=['permutation_a','permutation_b','appearance','misaligned'],anchors=['native','whitened','fixed'],
           cases=[dict(suite=s,task=t,init=i) for i in (19,43) for s in ('object','spatial','goal') for t in range(10) if t not in (2,7)],
           steps=6000,permutation_seeds=[7853,6271],
           prior='Selected after the independent 24-task replication with original fitted seeds found 70/144 vs 48/144 and 46/144 at fixed deployment. The results on new fit seeds and this new initialization cohort were unavailable when registering this mechanistic challenge.',
           training='Four additional arms at each of two matched seeds. Use identical source data, minibatch sampling, architectures, initialization, optimizer and exact marginal imitation objective. Spectrum controls independently permute the 32 scale weights among scene channels and apply a single distinct shared permutation to all 16 patch regions. Every metric retains the same global spectrum and exact feature tensor. The appearance arm reads the native metric on the unmixed frame representation with the same trainable motor and causal mixer. The misaligned arm circularly exchanges timing hazards between different batch rows during fitting. All seven motors deploy with fixed-eight timing.',
           test='Two new initializations on each of the 24 familiar instructions. Primary signed contrast true minus average over two spectrum-preserving permutations in fixed-clock placement. Other contrasts with each control separately. Compare by physical initialization and fit seed, intervals obtained by resampling the 24 instruction IDs. Report all arms even if original-seed effect fails to reproduce.')
    freeze(root/'protocol.json',d);return d


class CameraPrior(MetricMotor):
    def __init__(self,width,weights,appearance=False):
        super().__init__(width,weights);self.appearance=appearance
    def enriched(self,x,h):
        return x.flatten(-2) if self.appearance else super().enriched(x,h)


def derangement(gen):
    while True:
        pi=gen.permutation(32)
        if (pi!=np.arange(32)).all():return pi


def permuted(native,seed):
    gen=np.random.default_rng(seed);s=native.reshape(17,32)
    p,q=derangement(gen),derangement(gen)
    w=torch.cat([s[0,p][None],s[1:,q]],dim=0).reshape(-1)
    if not torch.equal(w.sort().values,native.reshape(-1).sort().values):raise ValueError('Spectrum changed')
    return w


def train(root,base,text_path):
    spec=protocol(root);rows=json.loads((base/'design.json').read_text())['splits']['train']
    bank=SensorBank(base,rows,'inertia');stats=source_stats(bank);w=scales(base/'projections.npz','inertia')
    with np.load(text_path) as f:
        lang=torch.tensor(f['tokens'],device='cuda').float();mask=torch.tensor(f['mask'],device='cuda').bool()
        lang=(lang*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
    out=root/'models';out.mkdir(exist_ok=True)
    for seed in spec['seeds']:
        for k in spec['new_arms']:
            id=f'{k}_{seed}';path=out/(id+'.pt');receipt=out/(id+'.json')
            if receipt.is_file():continue
            sw=permuted(w,spec['permutation_seeds'][('permutation_a','permutation_b').index(k)]) if k.startswith('permutation') else w
            rng=np.random.default_rng(seed+918);torch.manual_seed(seed)
            m=CameraPrior(lang.size(-1),sw,appearance=k=='appearance').cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.005)
            audit=[]
            for step in range(1,spec['steps']+1):
                ids=rng.integers(len(rows),size=48);off=(rng.random(len(ids))*(bank.size[ids]-CONTEXT-TICKS+1)).astype(int)
                x,q,p,g,y=bank.read(ids,off,stats,lang);u,h,_=m.outputs(x,q,p,g,'native')
                if k=='misaligned':h=h.roll(1,0)
                loss=objective(m,u,h,y,'native',.025)
                if not torch.isfinite(loss):raise ValueError(id)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2)
                if step in (1,1000,6000):
                    grad=m.residual[-1].weight.grad
                    audit.append(dict(step=step,loss=float(loss),deformation_grad=0. if grad is None else float(grad.norm()),mixer_grad=float(m.mix.weight_ih_l0.grad.norm())))
                opt.step()
            tmp=path.with_suffix('.part');torch.save(dict(weights=m.state_dict(),stats=stats,lang_dim=lang.size(-1),kind=k,seed=seed),tmp);tmp.replace(path)
            receipt.write_text(json.dumps(dict(audit=audit,spectrum_equal=torch.equal(w.flatten().sort().values,sw.flatten().sort().values),weights=sha256(path.read_bytes()).hexdigest(),metric=sw.ravel().tolist())))
            print(id,audit[-1],flush=True)
    (root/'fits.complete').write_text('8 fitted control models')


def native(root,base,server,shard):
    from metric_native import Camera,MetricRunner
    from native import test
    from native_anchor import AnchorAssets
    from sim_client import Sim
    from straight_runtime import VisualStream
    s=protocol(root);asset=Camera(AnchorAssets(load_vision=False),'inertia');pr=VisualStream(None,base/'projections.npz',source='inertia')
    sim=Sim(port=21889+shard,server=str(server),log=str(root/f'sim_{shard}.log'))
    try:
        for seed in s['seeds']:
            for k in s['anchors']+s['new_arms']:
                weights=(root.parent/'metric_replication/models'/f'new_{k}_{seed}.pt') if k in s['anchors'] else (root/'models'/f'{k}_{seed}.pt')
                ck=torch.load(weights,map_location='cuda',weights_only=True);m=CameraPrior(ck['lang_dim'],scales(base/'projections.npz','inertia'),k=='appearance').cuda().eval()
                m.load_state_dict(ck['weights']);dest=root/'trials'/k;dest.mkdir(parents=True,exist_ok=True)
                for i,r in enumerate(s['cases']):
                    if i%2==shard:test(sim,r,dest,'fixed','native',seed,m,ck['stats'],asset,pr,MetricRunner)
    finally:sim.close()
    (root/f'native_{shard}.complete').write_text('complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','native']);p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('source',type=Path);p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    a.root=a.root.resolve();torch.set_num_threads(2);torch.set_float32_matmul_precision('high' if a.phase=='fit' else 'highest')
    if a.phase=='fit':train(a.root,a.data,a.source)
    else:native(a.root,a.data,a.source,a.shard)
