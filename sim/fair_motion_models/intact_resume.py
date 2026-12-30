"""Fit each intact camera+motor once and release nested verified weights through a bounded mailbox."""
import base64,gc,hashlib,json,time
from pathlib import Path
import torch
from calibration import calibrate
from bridge_bank import BridgeBank
from resume_control import preload
from intact import IntactActor
from intact_stream import StreamingArtifacts
from objective import objective
import storage
from train import BACKBONE,digest_file,digest_state

ROOT=Path('/tmp/fair_motion_models');SPEC=json.loads((ROOT/'intact_protocol.json').read_text());storage.SOCKET='/tmp/fair_motion_intact_v1.sock'


def await_archive(assets,tag):
    # The disk-constrained worker holds one full-state packet at a time. Drop it only on independent mirror acknowledgment.
    marker=ROOT/('intact_archived_'+tag);digest=assets.hashes['models/'+tag+'.pt']
    start=time.monotonic()
    while not marker.exists():
        time.sleep(3)
        if int(time.monotonic()-start)%60<4:print('waiting for verified HDD mirror',tag,flush=True)
    assert marker.read_text().strip()==digest
    assets.release_model('models/'+tag+'.pt')


def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');bank=BridgeBank();vault=StreamingArtifacts()
    old=json.loads((ROOT/'intact_resume_manifest.json').read_text());preload(vault,old);bank.header={'design_sha256':old['original_source']['design'],'sha256':old['original_source']['source_compact_reference']}
    source=dict(protocol=digest_file(ROOT/'intact_protocol.json'),backbone=digest_file(BACKBONE),design=bank.header['design_sha256'],
                source_compact_reference=bank.header['sha256'],counts=bank.counts,side=112,
                scripts={f:digest_file(ROOT/f)for f in ('intact_fit.py','intact.py','full_bank.py','objective.py','model.py','prior_actor.py','bank.py','calibration.py')})
    source['resume']=dict(reason='Prior transfer interrupted; independently initialized actor replays all registered source draws',registered_source=old['hashes']['source.json'],runtime=digest_file(ROOT/'intact_resume.py'),loader=digest_file(ROOT/'bridge_bank.py'),controls_digests=old['norm'])
    for k,(mu,sd)in bank.stats.items():
        assert mu.tolist()==old['norm'][k+'_mean'] and sd.tolist()==old['norm'][k+'_sd']
    vault.put('resume_source.json',source)
    for seed in SPEC['seeds']:
        for mode in SPEC['actors']:
            if f'{mode}_{seed}_2400' in old['completed']:continue
            torch.manual_seed(seed);m=IntactActor(mode,112);m.camera.restore(BACKBONE);m.cuda()
            for k,(mu,sd) in bank.stats.items():getattr(m,k+'_mean').copy_(mu);getattr(m,k+'_sd').copy_(sd)
            param=dict(m.named_parameters());groups=[[],[],[]]
            for n,p in param.items():
                i=0 if n.startswith('camera.backbone.') else 1 if n.startswith('camera.head_') else 2
                groups[i].append(p)
            opt=torch.optim.AdamW([dict(params=x,lr=lr)for x,lr in zip(groups,[2e-6,3e-5,4e-4])],fused=True,weight_decay=.0003)
            init=digest_state(m.state_dict());caminit=digest_state(m.camera.state_dict());rng=torch.Generator(device='cuda').manual_seed(27101+seed)
            draws=hashlib.sha256();last=0;history=[];grad={};seconds=0.;active=0
            if seed==11:assert init==old['seed11_initial']
            (ROOT/'intact_resume_healthy').write_text(f'{mode} {seed} {init}')
            for budget in SPEC['nested_updates']:
                m.train();start=time.monotonic();torch.cuda.reset_peak_memory_stats()
                for step in range(last+1,budget+1):
                    idx=bank.draw('train',SPEC['batch'],rng);draws.update(idx.cpu().numpy().tobytes());opt.zero_grad(set_to_none=True)
                    loss,vals=objective(m,bank,idx);loss.backward()
                    if step==1:
                        if seed==11:assert abs(float(vals['aux'])-old['first_aux'])<2e-5
                        for n,p in param.items():
                            if p.grad is not None and (n.startswith('camera.backbone.encoder.layer.') and n.endswith('attention.q_proj.weight') or n in ['camera.backbone.embeddings.patch_embeddings.projection.weight','camera.head_cls.2.weight','camera.head_grid.weight','camera.read_grid.weight','camera.read_cls.weight','qkv.weight','motor.0.weight','path.0.weight','direction.weight']):grad[n]=float(p.grad.norm())
                        assert sum('q_proj.weight' in n and v>0 for n,v in grad.items())==12
                        active=sum(p.numel()for p in param.values()if p.grad is not None)
                    torch.nn.utils.clip_grad_norm_(m.parameters(),3);opt.step()
                    if mode in ('turn','direct'):m.query_price.add_(.001*(vals['expected_calls']-4)).clamp_(0,1.2)
                    if step in (1,10)or step%100==0:
                        vals={k:float(v)for k,v in vals.items()};history.append(dict(step=step,**vals));print(seed,mode,step,round(time.monotonic()-start,1),vals,flush=True)
                torch.cuda.synchronize();seconds+=time.monotonic()-start;peak=torch.cuda.max_memory_allocated()/1e9
                val=calibrate(m,bank);tag=f'{mode}_{seed}_{budget}'
                weights_key='models/'+tag+'.pt'
                if weights_key in old['hashes']:
                    # An interrupted independent actor replays from its origin to the last checkpoint. The older final file remains immutable.
                    from intact_stream import Writer
                    sink=Writer();torch.save(dict(mode=mode,seed=seed,updates=budget,side=112,state=m.state_dict()),sink)
                    original_record=json.loads(base64.b64decode(old['records']['models/'+tag+'.json']))
                    assert original_record['image_final_sha256']==digest_state(m.camera.state_dict())
                    assert original_record['schedule_sha256']==draws.hexdigest()
                    assert abs(original_record['calibration']['arm_mae']-val['arm_mae'])<1e-7
                    vault.put('replay/'+tag+'.json',dict(original=old['hashes'][weights_key],replayed=sink.digest.hexdigest(),raw_camera_sha=original_record['image_final_sha256'],source_arm_mae=val['arm_mae'],schedule=draws.hexdigest()));last=budget;continue
                sha=vault.publish_model(weights_key,dict(mode=mode,seed=seed,updates=budget,side=112,state=m.state_dict()))
                receipt=dict(mode=mode,seed=seed,steps=budget,weights=sha,sha256=sha,batch=2,seconds_optimizing=seconds,
                             params=sum(p.numel()for p in param.values()),active_parameters=active,image_parameters=sum(p.numel()for p in m.camera.parameters()),
                             initial_state_sha256=init,image_initial_sha256=caminit,image_final_sha256=digest_state(m.camera.state_dict()),
                             first_gradient_l2=grad,source=source,schedule_sha256=draws.hexdigest(),peak_allocated_gb=peak,calibration=val,training=history)
                vault.put('models/'+tag+'.json',receipt);print('PUBLISHED',tag,sha,val,flush=True);await_archive(vault,tag);last=budget
            del opt,m,param,groups,loss;gc.collect();torch.cuda.empty_cache()
    vault.put('fit.complete',{'models':18,'updates':3*3*2400})
    while not (ROOT/'intact.verified').exists():time.sleep(4)

if __name__=='__main__':main()
