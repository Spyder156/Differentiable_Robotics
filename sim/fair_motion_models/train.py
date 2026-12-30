"""Train every nested budget on identical source draws, and publish atomic frozen checkpoints."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import torch

from bank import Bank,LENGTH
from calibration import calibrate
from model import PixelActor
from objective import objective
from storage import Artifacts

BACKBONE=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')
SEEDS=(11,22,33)
MODES=('fixed','direct','turn','conventional')
BUDGETS=(600,2400,9600)
BATCH=16


def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()


def digest_state(state):
    h=hashlib.sha256()
    for k,t in sorted(state.items()):h.update(k.encode());h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def serialize(obj):
    f=io.BytesIO();torch.save(obj,f);return f.getvalue()


def setup(bank,seed,mode,inertia):
    torch.manual_seed(seed);m=PixelActor(mode);m.camera.load_state_dict(inertia);m=m.cuda()
    for k,(mu,sd) in bank.stats.items():getattr(m,k+'_mean').copy_(mu);getattr(m,k+'_sd').copy_(sd)
    camera=list(m.camera.parameters());camera_ids={id(p)for p in camera}
    rest=[p for p in m.parameters() if id(p)not in camera_ids]
    opt=torch.optim.AdamW([{'params':camera,'lr':.00016},{'params':rest,'lr':.00065}],
                          weight_decay=.0003)
    return dict(model=m,optimizer=opt,step=0,init=digest_state(m.state_dict()),camera_init=digest_state(m.camera.state_dict()),
                rng=torch.Generator(device='cuda').manual_seed(27101+seed),schedule=hashlib.sha256(),stats=[],seconds=0.)


def stage(r,stage,bank,assets,seed,mode,source):
    m=r['model'];opt=r['optimizer'];start=time.monotonic();grad_audit={}
    for step in range(r['step']+1,stage+1):
        if step==7201:
            for g in opt.param_groups:g['lr']*=.45
        m.train();idx=bank.draw('train',BATCH,r['rng']);r['schedule'].update(idx.cpu().numpy().tobytes())
        loss,summary=objective(m,bank,idx)
        opt.zero_grad(set_to_none=True);loss.backward()
        if step==1:
            names=dict(m.named_parameters())
            for name in ('camera.patch.weight','camera.blocks.0.qkv.weight','camera.blocks.1.qkv.weight',
                         'camera.spatial_head.weight','camera.global_head.2.weight','qkv.weight','path.0.weight','motor.0.weight'):
                grad=names[name].grad;grad_audit[name]=0 if grad is None else float(grad.norm())
            assert all(grad_audit[k]>0 for k in grad_audit if k.startswith('camera.'))
            r['gradient_audit']=grad_audit
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.0);opt.step()
        if mode in ('turn','direct'):
            m.query_price.add_(.001*(summary['expected_calls']-LENGTH/10)).clamp_(0,1.2)
        if step%100==0 or step in (1,10):
            vals={k:round(float(v),6)for k,v in summary.items()};vals.update(step=step,loss=round(float(loss),5),rate_price=float(m.query_price))
            r['stats'].append(vals);print(mode,seed,step,round(time.monotonic()-start,2),vals,flush=True)
    r['seconds']+=time.monotonic()-start;r['step']=stage
    val=calibrate(m,bank)
    state={k:v.detach().cpu()for k,v in m.state_dict().items()}
    tag=f'{mode}_{seed}_{stage}'
    data=serialize(dict(mode=mode,seed=seed,updates=stage,state=state))
    weights=assets.put('models/'+tag+'.pt',data)
    receipt=dict(mode=mode,seed=seed,steps=stage,batch=BATCH,weights=weights,sha256=weights,parameters=sum(p.numel()for p in m.parameters()),
                 visual_parameters=sum(p.numel()for p in m.camera.parameters()),source=source,
                 initial_state_sha256=r['init'],image_initial_sha256=r['camera_init'],image_final_sha256=digest_state(m.camera.state_dict()),
                 schedule_sha256=r['schedule'].hexdigest(),seconds_optimizing=r['seconds'],calibration=val,
                 first_gradient_l2=r['gradient_audit'],training=r['stats'])
    assets.put('models/'+tag+'.json',receipt)
    print('PUBLISHED',tag,weights,val['arm_mae'],val['calls'],val['fixed_calls'],flush=True)


def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    artifacts=Artifacts();bank=Bank();initial=PixelActor('fixed');initial.camera.from_source(BACKBONE)
    inertia={k:v.detach().clone() for k,v in initial.camera.state_dict().items()};del initial
    source=dict(counts=bank.counts,source_rgb_q_action_sha=bank.header['sha256'],roster_sha=bank.header['design_sha256'],
        pretrained_sha=digest_file(BACKBONE),visual_origin='Original v1c step6000, first 64 residual channels of blocks 0,11 and original CLS/grid heads. All retained tensors train.',
        source_scripts={p.name:digest_file(p)for p in Path(__file__).parent.glob('*.py')if p.name in ('train.py','objective.py','bank.py','model.py','pixels.py','prior_actor.py','calibration.py')})
    artifacts.put('source.json',source);cache={}
    order=[(s,m,k)for s in SEEDS for m in MODES for k in BUDGETS[:2]]
    order+= [(s,m,BUDGETS[-1])for s in SEEDS for m in MODES]
    for seed,mode,k in order:
        key=(seed,mode)
        if key not in cache:cache[key]=setup(bank,seed,mode,inertia)
        stage(cache[key],k,bank,artifacts,seed,mode,source)
    artifacts.put('fit.complete',dict(models=len(order),updates=3*4*9600))
    while not Path('/tmp/fair_motion_models/archive.verified').is_file():time.sleep(4)


if __name__=='__main__':main()
