"""Repeat the compact learning experiment with an ordinary angle and its cut-gradient ablation."""
import hashlib,json,time
from pathlib import Path
import torch
import train
import storage
from compressed_bank import CompressedBank, DeviceCompressedBank
from curvature_resume_store import ResumeStore
from calibration import calibrate
from curvature import CurvatureActor,KINDS
from objective import objective
from train import BACKBONE,digest_file,digest_state,serialize

ROOT=Path('/tmp/fair_motion_models');storage.SOCKET='/tmp/fair_motion_curvature_v1.sock'


def main(device_cache=False):
    manifest = "curvature_device_manifest.json" if device_cache else "curvature_resume_manifest.json"
    bank_class = DeviceCompressedBank if device_cache else CompressedBank
    prefix = "device_" if device_cache else ""
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');old=json.loads((ROOT/manifest).read_text());assets=ResumeStore(old);bank=bank_class();bank.header={'sha256':bank.packet_meta['source'],'design_sha256':old['original_source']['roster_sha']};assets.put(prefix+'compressed_source.json',bank.packet_meta);initial=CurvatureActor('magnitude');initial.camera.from_source(BACKBONE)
    image=initial.camera.state_dict();source=dict(counts=bank.counts,source_rgb_q_action_sha=bank.header['sha256'],roster_sha=bank.header['design_sha256'],pretrained_sha=digest_file(BACKBONE),protocol=digest_file(ROOT/'curvature_protocol.json'),scripts={n:digest_file(ROOT/n)for n in ['curvature.py','curvature_fit.py','objective.py','model.py','prior_actor.py','bank.py','calibration.py']});source['resume']=dict(original=old['hashes']['source.json'],runtime=digest_file(ROOT/'curvature_resume.py'),loader=digest_file(ROOT/'compressed_bank.py'));assets.put(prefix+'resume_source.json',source)
    for seed in train.SEEDS:
        for mode in KINDS:
            if f'{mode}_{seed}_9600'in old['completed']:continue
            torch.manual_seed(seed);m=CurvatureActor(mode);m.camera.load_state_dict(image);m.cuda()
            for k,(mu,sd)in bank.stats.items():getattr(m,k+'_mean').copy_(mu);getattr(m,k+'_sd').copy_(sd)
            camera=list(m.camera.parameters());ids={id(p) for p in camera};others=[p for p in m.parameters() if id(p)not in ids]
            opt=torch.optim.AdamW([dict(params=camera,lr=.00016),dict(params=others,lr=.00065)],weight_decay=.0003)
            init=digest_state(m.state_dict());caminit=digest_state(m.camera.state_dict());rng=torch.Generator(device='cuda').manual_seed(27101+seed);draws=hashlib.sha256();last=0;seconds=0.;stats=[];grads={}
            for budget in train.BUDGETS:
                m.train();start=time.monotonic()
                for step in range(last+1,budget+1):
                    if step==7201:
                        for group in opt.param_groups:group['lr']*=.45
                    idx=bank.draw('train',16,rng);draws.update(idx.cpu().numpy().tobytes());opt.zero_grad(set_to_none=True)
                    loss,v=objective(m,bank,idx);loss.backward()
                    if step==1:
                        names=['camera.patch.weight','camera.blocks.0.qkv.weight','camera.blocks.1.qkv.weight','qkv.weight','motor.0.weight','path.0.weight','plan.0.weight','direction.weight']
                        for n in names:
                            g=dict(m.named_parameters())[n].grad;grads[n]=0. if g is None else float(g.norm())
                        assert grads['camera.patch.weight']>0 and grads['direction.weight']==0 and (grads['path.0.weight']>0)==(mode=='magnitude')
                    torch.nn.utils.clip_grad_norm_(m.parameters(),3.);opt.step();m.query_price.add_(.001*(v['expected_calls']-4)).clamp_(0,1.2)
                    if step in(1,10)or step%100==0:
                        stats.append(dict(step=step,**{k:float(x)for k,x in v.items()}));print(mode,seed,step,round(time.monotonic()-start,1),stats[-1],flush=True)
                seconds+=time.monotonic()-start;val=calibrate(m,bank);tag=f'{mode}_{seed}_{budget}'
                sha=assets.put('models/'+tag+'.pt',serialize(dict(mode=mode,seed=seed,updates=budget,state={k:v.cpu()for k,v in m.state_dict().items()})))
                assets.put('models/'+tag+'.json',dict(mode=mode,seed=seed,steps=budget,weights=sha,sha256=sha,batch=16,seconds_optimizing=seconds,initial_state_sha256=init,image_initial_sha256=caminit,image_final_sha256=digest_state(m.camera.state_dict()),first_gradient_l2=grads,source=source,schedule_sha256=draws.hexdigest(),calibration=val,training=stats));last=budget
    assets.put('fit.complete',dict(models=18,updates=3*2*9600))
    while not (ROOT/'curvature.verified').is_file():time.sleep(4)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device-cache', action='store_true')
    main(parser.parse_args().device_cache)
