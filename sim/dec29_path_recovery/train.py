"""Train 30 matched causal recovery gates and freeze checkpoints before fresh test scoring."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from model import Gate,KINDS,norm,losses
from fund import threshold
from protocol import sha,write

def load(root,key):
    with np.load(root/(key+'.npz')) as f:return {k:f[k] for k in f}
def score_model(net,x,mu,sd):
    with torch.inference_mode():return torch.cat([net(norm(v,mu,sd)) for v in x.split(32)]).cpu().numpy()
def fit(root):
    torch.set_num_threads(int(os.environ.get('FIT_THREADS','3')));torch.set_num_interop_threads(1)
    raw=load(root,'train');cal=load(root,'calibration');out=root/'models';out.mkdir(exist_ok=True)
    scaler={};meta={};t0=time.time()
    for size in ('full','quarter'):
        keep=np.arange(len(raw['x']))
        if size=='quarter':
            keep=np.array([i for group in range(30) for i in sorted(np.where(raw['groups']==group)[0],key=lambda j:hashlib.sha256(('quarter/'+str(raw['ids'][j])).encode()).digest())[:2]])
        x=torch.from_numpy(raw['x'][keep].astype('float32'));r=torch.from_numpy(raw['r'][keep].astype('float32'));v=torch.from_numpy(cal['x'].astype('float32'))
        mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.015);xx=norm(x,mu,sd)
        scaler[size]=raw['ids'][keep].tolist()
        for kind in KINDS:
            for seed in (11,22,33):
                key=f'{size}_{kind}_{seed}';fp=out/(key+'.pt');record=out/(key+'.json')
                if record.exists() and fp.exists():
                    meta[key]=json.loads(record.read_text());assert meta[key]['checkpoint']==sha(fp);continue
                torch.manual_seed(seed);model=Gate(kind);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
                batchgen=torch.Generator().manual_seed(seed+739);first=None;grad_audit=None
                for update in range(400):
                    ix=torch.randint(len(x),(24,),generator=batchgen);s,forecast=model(xx[ix],True);loss=losses(s,r[ix],forecast);optimizer.zero_grad();loss.backward()
                    if update==0:
                        first=float(loss.detach());grad_audit={m:float(p.grad.norm()) for m,p in model.named_parameters() if p.grad is not None}
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                model.eval();sv=score_model(model,v,mu,sd);st=score_model(model,x,mu,sd)
                causal=[]
                with torch.no_grad():
                    base=norm(v[:4],mu,sd);original=model(base)
                    for j,t in enumerate((31,33,35)):
                        edit=base.clone();edit[:,t+1:]+=torch.randn_like(edit[:,t+1:])*3
                        causal.append(float((model(edit)[:,:j+1]-original[:,:j+1]).abs().max()))
                assert max(causal)<2e-6
                with fp.with_suffix('.part').open('wb') as f:torch.save(dict(state=model.state_dict(),mu=mu,sd=sd,kind=kind),f)
                fp.with_suffix('.part').replace(fp)
                info=dict(checkpoint=sha(fp),seed=seed,kind=kind,training_samples=len(x),updates=400,parameters=sum(p.numel() for p in model.parameters()),
                    initial_loss=first,final_minibatch_loss=float(loss.detach()),train_stage_mse=float(np.mean((st-(r[:,1:]-r[:,:1]).numpy())**2)),val_threshold=threshold(sv),cal_scores=sv.tolist(),
                    full_boundary_gradients=grad_audit,max_future_leak=max(causal),validation_uses_native_labels=False)
                write(record,info);meta[key]=info;print('frozen',key,len(x),round(info['train_stage_mse'],4),flush=True)
    write(root/'fit_lock.json',dict(models={k:v['checkpoint'] for k,v in meta.items()},train=sha(root/'train.npz'),calibration=sha(root/'calibration.npz'),
          full_and_quarter_source_ids=scaler,code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('fund.py')]},
          device='CPU / original authorized RunPod; no GPU contention for training',wall_seconds=time.time()-t0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);fit(p.parse_args().root)

