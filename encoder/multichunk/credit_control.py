"""Geometry trained through its destinations only, with direct boundary credit stopped."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from anchor import BASE,components
from multichunk import Mixer
from train import calibrate,read_episodes,sample,segment_costs,window_batch


def seal(out,name,model,seed,val,steps,details):
    threshold,cal=calibrate(model.eval(),val,'geometry');dest=out/f'{name}_s{seed}.pt';tmp=dest.with_suffix('.part')
    torch.save(dict(model=model.state_dict(),inertia_dim=model.inertia_dim,mode='geometry',threshold=threshold,seed=seed,calibration=cal,steps=steps),tmp);tmp.replace(dest)
    (out/f'{name}_s{seed}.json').write_text(json.dumps(dict(name=name,seed=seed,steps=steps,threshold=threshold,calibration=cal,sha256=sha256(dest.read_bytes()).hexdigest(),**details),indent=2));print('sealed',dest,cal,flush=True)


def run(base):
    torch.set_float32_matmul_precision('high');meta=json.loads((base/'cache/manifest.json').read_text());pol,dec=components('cuda');norm={k:torch.as_tensor(v,device='cuda') for k,v in dict(np.load(BASE/'norm.npz')).items()}
    for inertia in (False,True):
        family='inertia_models' if inertia else 'models';out=base/'ablations'/family;out.mkdir(parents=True,exist_ok=True);train=read_episodes(base/'cache',meta['splits']['train'],inertia);val=read_episodes(base/'cache',meta['splits']['validation'],inertia)
        for seed in (11,22,33):
            torch.manual_seed(seed);model=Mixer(2304 if inertia else 0).cuda()
            if inertia:
                matched=torch.load(base/family/f'geometry_s{seed}.pt',map_location='cuda',weights_only=True)['model'];model.imu_mean.copy_(matched['imu_mean']);model.imu_std.copy_(matched['imu_std'])
            details=dict(manifest_sha256=sha256((base/'cache/manifest.json').read_bytes()).hexdigest(),family=family)
            if not (out/f'initial_s{seed}.json').exists():seal(out,'initial',model,seed,val,0,details)
            if (out/f'detached_s{seed}.json').exists():continue
            model.train();rng=np.random.default_rng(seed);opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.005)
            for step in range(1,601):
                ee=[train[i] for i in rng.integers(len(train),size=6)];starts=[10*int(rng.integers((len(e['a'])-60)//10+1)) for e in ee];schedule_rng=np.random.default_rng(100000*seed+step)
                z,h,row,idx,a=window_batch(model,ee,starts,60);sc=model.scores(h,'geometry')[row,idx]
                _,cuts=sample(sc.detach().cpu().numpy(),'geometry',schedule_rng,3)
                costs,_=segment_costs(model,pol,dec,ee,starts,z,h[row,idx],a,cuts,3,norm,schedule_rng,False)
                loss=costs.mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                if step%200==0:print(family,seed,step,float(loss.detach()),flush=True)
            seal(out,'detached',model,seed,val,600,details)
        del train,val


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);run(p.parse_args().base)
