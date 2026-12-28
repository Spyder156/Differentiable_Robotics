"""Freeze trained visual cameras and evaluate completely separate demonstration and native readouts."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from camera import sha,write
from native_train import setup
from evaluate import score
from physical import encode,srcfit,fit,apply

def train_cond(root,tag,roster):
    p=root/'physical';path=p/(tag+'_conditioned.json')
    if path.exists():return
    x=torch.tensor(np.load(p/(tag+'_features.npz'))['x'],device='cuda').float()
    y=torch.tensor(np.load(p/'actual_native.npz')['delta'],device='cuda').float()
    tr=np.array([r['part']=='train' for r in roster]);va=np.array([r['part']=='validation' for r in roster]);mu=y[tr].mean(0);sigma=(y[tr]-mu).flatten(0,2).std(0).clamp_min(1.)
    headsets=[];scores=[]
    for t in range(2):
        resid=y[:,t]-mu[t];comp=[]
        for lam in (.003,.03,.3):
            heads=[fit(x[tr,0,t,c],resid[tr,c],lam) for c in range(7)]
            pred=torch.stack([apply(x[va,0,t,c],heads[c]) for c in range(7)],1)
            loss=(((pred-resid[va])/sigma)**2).mean().item();comp.append((loss,lam,heads))
        idx=min(range(len(comp)),key=lambda i:comp[i][0]);headsets.append([{k:v.cpu() for k,v in h.items()} for h in comp[idx][2]])
        scores.append(dict(lambda_chosen=comp[idx][1],validation=[list(q[:2]) for q in comp]))
    dst=p/(tag+'_conditioned.pt');torch.save(dict(mu=mu.cpu(),heads=headsets),dst)
    write(path,dict(calibration=scores,weights=sha(dst),features=sha(p/(tag+'_features.npz'))))

def score_native(root,tag,roster):
    p=root/'physical';output=p/(tag+'_endpoint.json')
    if output.exists():return
    active=[i for i,r in enumerate(roster) if r['part']!='train'];d=np.load(p/(tag+'_features.npz'))
    x=torch.tensor(d['x'][active],device='cuda').float();rms=d['rms'][active];q=np.load(p/'actual_native.npz')['delta'][active]
    abs_ck=p/(tag+'_inverse.pt');abmeta=json.loads((p/(tag+'_readout.json')).read_text());assert sha(abs_ck)==abmeta['weight'];abs_heads=torch.load(abs_ck,map_location='cuda',weights_only=True)
    m=json.loads((p/(tag+'_conditioned.json')).read_text());cc=p/(tag+'_conditioned.pt');assert sha(cc)==m['weights'];cond=torch.load(cc,map_location='cuda',weights_only=True);mu=cond['mu']
    records=[];abs_out=[];res_out=[]
    for t in range(2):
        preds=[];res=[]
        for v,view in enumerate(('clean','shift')):
            est=apply(x[:,v,t],abs_heads[t]).cpu().numpy();choice=est[...,:7].argmax(-1);preds.append(est)
            pred=torch.stack([apply(x[:,v,t,c],cond['heads'][t][c]) for c in range(7)],1);rc=(pred+mu[t]).cpu().numpy();res.append(rc)
            base=mu[t].cpu().numpy()
            for j,i in enumerate(active):
                row=roster[i];truth=q[j,t];err=est[j,:,7:]-truth;ec=rc[j]-truth;eb=base-truth
                sens=rms[j,0,t];delta=truth[1:]-truth[0]
                records.append(dict(key=row['key'],part=row['part'],group=row['native_transfer_group'],suite=row['suite'],task=row['task'],init=row['init'],horizon=(4,8)[t],view=view,
                    accuracy=float((choice[j]==np.arange(7)).mean()),eef_mm=float(np.linalg.norm(err[:,:3],axis=1).mean()),jaw_mm=float(abs(err[:,3]).mean()),
                    conditional_eef_mm=float(np.linalg.norm(ec[:,:3],axis=1).mean()),conditional_jaw_mm=float(abs(ec[:,3]).mean()),prior_eef_mm=float(np.linalg.norm(eb[:,:3],axis=1).mean()),prior_jaw_mm=float(abs(eb[:,3]).mean()),
                    cond_xyz_mse=float(np.square(ec[:,:3]).mean()),cond_jaw_mse=float(np.square(ec[:,3]).mean()),prior_xyz_mse=float(np.square(eb[:,:3]).mean()),prior_jaw_mse=float(np.square(eb[:,3]).mean()),
                    arm_rms=float(sens[1]),jaw_rms=float(sens[0]),optical=float(sens[2]),arm_ratio=float(sens[1]/sens[2]),jaw_ratio=float(sens[0]/sens[2]),effect_arm_mm=float(np.linalg.norm(delta[1:,:3],axis=1).mean()),effect_jaw_mm=float(abs(delta[0,3]))))
        abs_out.append(np.stack(preds,1));res_out.append(np.stack(res,1))
    np.savez_compressed(p/(tag+'_exact.npz'),indices=np.array(active),truth=q,absolute=np.stack(abs_out,2).astype(np.float16),conditional=np.stack(res_out,2).astype(np.float16),source_command_mean=mu.cpu().numpy())
    write(output,dict(rows=records,units='physical mm for xyz/jaw, mean squared residual in squared mm for conditioned fits',lock=sha(root/'source_probe_lock.json')))

def run(base):
    torch.set_num_threads(1)
    while not (base/'native_training/fit_lock.json').exists():time.sleep(4)
    root,ds,roster=setup(base);h=np.load('/tmp/continuity-camera-hidden/branch.npy',mmap_mode='r')
    arms=json.loads((root/'fit_lock.json').read_text())['arms'];gen=torch.Generator(device='cuda').manual_seed(8855)
    projection=torch.randn(2304,256,device='cuda',generator=gen)/2304**.5
    for tag,meta in arms.items():
        encode(root,ds,tag,meta,roster,h,projection);srcfit(root,tag,roster);train_cond(root,tag,roster);print('Recalibrated',tag,flush=True)
    p=root/'physical';write(root/'source_probe_lock.json',dict(fits=sha(root/'fit_lock.json'),protocol=sha(base/'code/NATIVE_TRAIN_PROTOCOL.md'),split=sha(root/'split.json'),program=sha(Path(__file__)),readouts={tag:[sha(p/(tag+'_readout.json')),sha(p/(tag+'_conditioned.json'))] for tag in arms},time=time.time()))
    for tag in arms:score_native(root,tag,roster)
    basis=torch.randn(2304,96,device='cuda',generator=torch.Generator(device='cuda').manual_seed(8854))/2304**.5
    for tag,meta in arms.items():score(root,ds,tag,'fixed',meta['fixed_sha'],meta['threshold'],basis,True)
    write(root/'complete.json',dict(physical={k:sha(p/(k+'_endpoint.json')) for k in arms},demo={k:sha(root/'evaluation'/(k+'_fixed.json')) for k in arms},source_freeze=sha(root/'source_probe_lock.json'),time=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
