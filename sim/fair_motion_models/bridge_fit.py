"""Compact 112px actors matched exactly to the full model's sampled windows and shared initialization."""
import gc,hashlib,json,time
from pathlib import Path
import torch
import storage
from bridge import BridgeActor
from bridge_bank import BridgeBank
from calibration import calibrate
from intact import IntactActor
from objective import objective
from train import BACKBONE,digest_file,digest_state,serialize

R=Path('/tmp/fair_motion_models');storage.SOCKET='/tmp/fair_motion_bridge_v1.sock'


def initial(seed,bank):
    # Reconstruct the actual intact initialization once per seed, independent of outcomes or full-model training.
    torch.manual_seed(seed);reference=IntactActor('fixed');shared={k:v.detach().clone()for k,v in reference.state_dict().items()if not k.startswith('camera.')or k.startswith(('camera.read_cls.','camera.read_grid.'))};del reference;gc.collect()
    m=BridgeActor('fixed');m.camera.restore(BACKBONE);m.load_state_dict(shared,strict=False)
    for k,(mu,sd)in bank.stats.items():getattr(m,k+'_mean').copy_(mu.cpu());getattr(m,k+'_sd').copy_(sd.cpu())
    return m.state_dict(),digest_state(shared),digest_state({k:v for k,v in shared.items()if k.startswith('camera.')})


def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');store=storage.Artifacts();bank=BridgeBank();source=dict(roster=digest_file(Path('/tmp/aktok_dualview_source_20261229/design.json')),original=digest_file(BACKBONE),counts=bank.counts,protocol=digest_file(R/'bridge_protocol.json'),source={n:digest_file(R/n)for n in ('bridge_fit.py','bridge.py','bridge_bank.py','intact.py','full_bank.py','model.py','objective.py','calibration.py','prior_actor.py')});store.put('source.json',source)
    for seed in (11,22,33):
        state,shared,readout=initial(seed,bank)
        for mode in ('fixed','direct','turn'):
            m=BridgeActor(mode).cuda();m.load_state_dict(state);init=digest_state(m.state_dict());cam=digest_state(m.camera.state_dict());groups=[[],[],[]]
            for n,p in m.named_parameters():
                group=1 if n.startswith(('camera.head_cls.','camera.head_grid.')) else 0 if n.startswith('camera.') and not n.startswith(('camera.read_cls.','camera.read_grid.')) else 2;groups[group].append(p)
            opt=torch.optim.AdamW([dict(params=v,lr=lr)for v,lr in zip(groups,(2e-6,3e-5,4e-4))],fused=True,weight_decay=.0003);rng=torch.Generator(device='cuda').manual_seed(27101+seed);draws=hashlib.sha256();last=0;history=[];secs=0.;grads={};active=0
            for budget in (600,2400):
                m.train();t=time.monotonic()
                for step in range(last+1,budget+1):
                    idx=bank.draw('train',2,rng);draws.update(idx.cpu().numpy().tobytes());opt.zero_grad(set_to_none=True);loss,vals=objective(m,bank,idx);loss.backward()
                    if step==1:
                        active=sum(p.numel()for p in m.parameters()if p.grad is not None);grads={n:float(p.grad.norm())for n,p in m.named_parameters()if p.grad is not None and n in ('camera.patch.weight','camera.blocks.0.qkv.weight','camera.blocks.1.qkv.weight','camera.head_cls.2.weight','camera.head_grid.weight','camera.read_cls.weight','camera.read_grid.weight','qkv.weight','motor.0.weight','path.0.weight')};assert all(v>0 for v in grads.values());(R/'bridge.ready').write_text('real source gradient\n')
                    torch.nn.utils.clip_grad_norm_(m.parameters(),3);opt.step()
                    if mode in ('turn','direct'):m.query_price.add_(.001*(vals['expected_calls']-4)).clamp_(0,1.2)
                    if step in(1,10)or step%100==0:
                        record=dict(step=step,**{k:float(v)for k,v in vals.items()});history.append(record);print(seed,mode,step,round(time.monotonic()-t,1),record,flush=True)
                secs+=time.monotonic()-t;val=calibrate(m,bank);tag=f'{mode}_{seed}_{budget}';w=store.put('models/'+tag+'.pt',serialize(dict(mode=mode,seed=seed,updates=budget,side=112,state={k:v.cpu()for k,v in m.state_dict().items()})))
                store.put('models/'+tag+'.json',dict(seed=seed,mode=mode,steps=budget,batch=2,weights=w,sha256=w,initial_state_sha256=init,image_initial_sha256=cam,image_final_sha256=digest_state(m.camera.state_dict()),shared_intact_initializer=shared,projection_initializer=readout,schedule_sha256=draws.hexdigest(),first_gradient_l2=grads,active_parameters=active,image_parameters=sum(p.numel()for p in m.camera.parameters()),seconds_optimizing=secs,calibration=val,source=source,training=history));last=budget
            del m,opt,groups,loss;gc.collect();torch.cuda.empty_cache()
    store.put('fit.complete',dict(models=18,updates=21600))
    while not(R/'bridge.verified').exists():time.sleep(10)

if __name__=='__main__':main()
