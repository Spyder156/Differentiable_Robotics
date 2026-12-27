"""Train fixed-visual JEPA dynamics under matched native versus whitened metrics."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from metric_runtime import inverse_whitening
from straight_model import World
from train import Episodes,atomic,sha


def protocol(root,data):
    out=root/'coordinate_world';out.mkdir(exist_ok=True)
    plan=dict(origin='The same retained v1c coordinates bent 33.5 degrees before and 97.8 after whitening on the already examined 379 demonstrations. Corrective experiment registered before separate 30-start native task-excluded 7-way planning cohort became available. The original 16-state/3-action diagnostic is explicitly exploratory.',
              source=sha(data/'design.json'),pca=sha(data/'projections.npz'),seeds=[11,22,33],steps=6000,batch=32,
              cameras=['inertia','raw'],training=['white: existing fixed_world trained on whitened coordinates and white loss','weighted: whitened input and same world architecture, squared forecast error weighted in native retained-PC geometry','native: same frozen image information expressed in globally scaled unwhitened coordinates, ordinary Euclidean forecast loss'],
              inference='Score the identical predicted endpoint and target under two metrics, current 17x32 whitened and native 17x32 retained. Both query the identical candidate set, scores have no fitted threshold or test calibration. Cross training and inference metrics, compare physical placement of jaw/EEF and action-goal identification on all seven native action paths.',
              samples='Fixed final checkpoint, same minibatches/seeds/optimizer as frozen white worlds. No physical branch outcomes in fitting or selecting these estimators. Native source supervised counterfactual arms run separately.',
              code=sha(Path(__file__)),scales={k:inverse_whitening(data/'projections.npz',k,global_normalize=False)[[0,1]].tolist() for k in ['raw','inertia']})
    lock=out/'protocol.json'
    if lock.exists():assert json.loads(lock.read_text())==plan
    else:atomic(lock,plan)
    return out,lock


def run(root,data):
    out,lock=protocol(root,data);folder=out/'models';folder.mkdir(exist_ok=True)
    splits=json.loads((data/'design.json').read_text())['splits']
    for source in ['inertia','raw']:
        bank=Episodes(data,splits['train'],source);val=Episodes(data,splits['validation'],source)
        scales=inverse_whitening(data/'projections.npz',source,'cuda');norm=(bank.a.mean(0),bank.a.std(0).clamp_min(.001))
        for seed in [11,22,33]:
            for mode in ['weighted','native']:
                key=f'{source}_{mode}_{seed}';path=folder/(key+'.pt');receipt=folder/(key+'.json')
                if receipt.exists():assert sha(path)==json.loads(receipt.read_text())['sha256'];continue
                torch.manual_seed(seed);net=World().cuda();net.encoder=torch.nn.Identity();opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.002)
                rng=torch.Generator(device='cuda').manual_seed(seed+701);t0=time.monotonic();validations=[]
                for step in range(1,6001):
                    x,a=bank.batch(rng,32,norm);z=x*scales if mode=='native' else x
                    y=net.predict(z,a);delta=y-z[:,4:]
                    loss=(delta if mode=='native' else delta*scales).square().mean()
                    if not torch.isfinite(loss):raise ValueError((key,step))
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    if step in (750,3000,6000):
                        vg=torch.Generator(device='cuda').manual_seed(50019);rr=[]
                        with torch.no_grad():
                            for ii in range(20):
                                vx,va=val.batch(vg,32,norm,4);vz=vx*scales if mode=='native' else vx
                                p=net.predict(vz,va)
                                err=p-vz[:,4:];hold=vz[:,3:4]-vz[:,4:]
                                native_err=err if mode=='native' else err*scales;native_hold=hold if mode=='native' else hold*scales
                                rr.append([float(native_err.square().mean()),float(native_hold.square().mean())])
                        validations.append(dict(step=step,metrics=np.mean(rr,0).tolist()))
                tmp=path.with_suffix('.part');torch.save(dict(world=net.state_dict(),source=source,coordinates=mode,action_norm=norm,seed=seed),tmp);tmp.replace(path)
                atomic(receipt,dict(sha256=sha(path),protocol=sha(lock),validation=validations,seconds=time.monotonic()-t0));print(key,validations[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('--register',action='store_true');a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    if a.register:protocol(a.root,a.data)
    else:run(a.root,a.data)

