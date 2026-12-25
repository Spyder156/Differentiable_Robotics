"""Compare causal posterior and innovations on complete task-held-out histories."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from evaluate import aggregate,identity_readout
from prepare import protocol
from readouts import MotorProbe,identity_x,load_twin,words
from representation import measures
from state_readout import StateSource,load_projected,source_names
from state_train import Projector,ema,file_hash


def spectrum(x):
    e=np.linalg.eigvalsh(x.T@x).clip(0,None)[::-1];p=e/e.sum();v=p[p>1e-9]
    return dict(top3_variance=float(p[:3].sum()),participation_ratio=float(1/(p@p)),effective_rank=float(np.exp(-(v*np.log(v)).sum())))


@torch.inference_mode()
def shifted_responses(source,x,stamp,clean,shifted):
    n=len(stamp);hs=x[None].expand(2*n,-1,-1).clone();ix=torch.tensor(stamp,device=x.device).repeat(2);ind=torch.arange(2*n,device=x.device);hs[ind,ix]=torch.cat((clean,shifted))
    if source.part=='raw':z=hs
    elif source.part=='ema_bandwidth':z=ema(hs,source.alpha)
    else:
        post,innov=source.net(hs);z=source.net.representation(post,innov,source.part)
    at=z[ind,ix];return (at[n:]-at[:n]).norm(dim=-1).cpu().numpy()


@torch.inference_mode()
def score(root,source,rows,twin,lang):
    ck=torch.load(root/'probes'/f'{source.name}.pt',weights_only=True,map_location='cpu');pca={k:v.cuda() for k,v in ck['pca'].items()};motor=MotorProbe().cuda().eval();motor.load_state_dict(ck['model']);am=ck['am'].cuda();sd=ck['sd'].cuda();records=[];pooled=[]
    for start in range(0,len(rows),16):
        batch=rows[start:start+16];states=[source.encode_projected(e['x']) for e in batch];features=[(((z-pca['mean'])@pca['basis'])/pca['std']).clamp(-8,8) for z in states];pred=motor(pad_sequence(features,batch_first=True),lang[[r['task'] for r in batch]])
        for j,(z,e) in enumerate(zip(states,batch)):
            a=e['a'];n=len(a);estimate=pred[j,:n];mae=(estimate-(a-am)/sd).abs();g=estimate[:,6]*sd[6]+am[6];grip_ok=(g.sign()==a[:,6].sign()).float();switch=torch.zeros(n,device=a.device,dtype=torch.bool);switch[1:]=a[1:,6].sign()!=a[:-1,6].sign();near=switch.clone();near[1:]|=switch[:-1];near[2:]|=switch[:-2]
            zn=z.cpu().numpy();delta=np.diff(zn,axis=0);step=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))));shift=shifted_responses(source,e['x'],e['t'],e['clean'],e['translated'])/max(step,1e-8);pooled.append(zn[np.linspace(0,n-1,6,dtype=int)].copy())
            records.append(dict(episode=e['id'],task=e['task'],frames=n,mae=float(mae.mean()),mae_xyz=float(mae[:,:3].mean()),grip=float(grip_ok.mean()),grip_after_switch_correct=int(grip_ok[near].sum()),switch_frames=int(near.sum()),mae_after_switch_sum=float(mae[near].mean(dim=1).sum()),geometry=measures(zn),jitter_to_motion_1px=float(np.median(shift[e['shift_size']==1])),jitter_to_motion_2px=float(np.median(shift[e['shift_size']==2]))))
    p=np.stack(pooled);allx=p.reshape(-1,p.shape[-1]);within=(p-p.mean(axis=1,keepdims=True)).reshape(allx.shape);return dict(episodes=records,identity=identity_readout(identity_x(source,twin),twin,ck['identity']),pooled=dict(all=spectrum(allx-allx.mean(0)),episode_centered=spectrum(within)),probe_val_mae=ck['validation_mae'],probe_selected_step=ck['motor_step'])


def grouped(seeds):
    table,by=aggregate(seeds);rows=seeds[0]['episodes'];tasks=sorted(set(e['task'] for e in rows));n=sum(e['switch_frames'] for e in rows)
    for k,out in [('grip_after_switch_correct','grip_sign_after_switch'),('mae_after_switch_sum','mae_after_switch')]:
        table[out]=float(np.mean([sum(e[k] for e in s['episodes'])/n for s in seeds]));by[out]=np.array([np.mean([sum(e[k] for e in s['episodes'] if e['task']==t)/sum(e['switch_frames'] for e in rows if e['task']==t) for s in seeds]) for t in tasks]);table['switch_frames']=n
    return table,by


def run(previous,root):
    probes=json.loads((root/'probe_freeze.json').read_text());freeze=json.loads((root/'freeze.json').read_text());assert probes['encoder_freeze']==file_hash(root/'freeze.json');assert all(file_hash(root/'probes'/f'{k}.pt')==v for k,v in probes['weights'].items());out=root/'results';out.mkdir(exist_ok=True)
    torch.set_float32_matmul_precision('high');projector=Projector(root/'projection.pt');splits,_=protocol(previous);rows=load_projected(splits['unseen'],projector);twin=load_twin('test');lang=words()
    for e in rows:
        with np.load(previous/'jitter/unseen'/e['file']) as f:e.update(t=f['t'],clean=projector(torch.from_numpy(f['clean'])),translated=projector(torch.from_numpy(f['translated'])),shift_size=np.max(abs(f['xy']),axis=1))
    results={};alpha_sources={}
    for name in source_names():
        dest=out/f'{name}.json';source=StateSource(root,name,projector);alpha=getattr(source,'alpha',None)
        if not dest.exists():
            if alpha is not None and alpha in alpha_sources:dest.write_bytes(alpha_sources[alpha].read_bytes())
            else:
                report=score(root,source,rows,twin,lang);tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(dest)
        if alpha is not None:alpha_sources[alpha]=dest
        results[name]=json.loads(dest.read_text());print('evaluated',name,flush=True)
    table={};by={}
    for key in ('joint','posterior','innovation','ema_bandwidth','ema025','raw192'):
        seeds=[results[key]] if key in ('raw192','ema025') else [results[f'{key}_s{s}'] for s in (11,22,33)];table[key],by[key]=grouped(seeds)
    for key in ['raw_dino','ema_dino','inertia_v1c','pca_anchor']:
        table[key],by[key]=aggregate([json.loads((previous/'results'/f'{key}.json').read_text())]);table[key]['source']='Existing frozen representation/probe study, same held-out streams.'
    pairs=[(a,b) for a in ['joint','posterior','innovation'] for b in ['ema_bandwidth','ema025','raw192','inertia_v1c']]+[('joint','posterior'),('joint','innovation')];intervals={}
    for a,b in pairs:
        intervals[a+'_minus_'+b]={}
        for k in by[a].keys()&by[b].keys():
            d=by[a][k]-by[b][k];rng=np.random.default_rng(12331);bootstrap=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);intervals[a+'_minus_'+b][k]=dict(delta=float(np.mean(d)),task_cluster95=np.percentile(bootstrap,[2.5,97.5]).tolist())
    (out/'summary.json').write_text(json.dumps(dict(encoder_freeze=freeze['utc'],probe_freeze=probes['utc'],ema_alpha=freeze['alpha'],relative_speeds_validation=freeze['speeds'],table=table,comparisons=intervals),indent=2));print('complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
