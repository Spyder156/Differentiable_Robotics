"""Measure the effect of removing nuisance directions on old benchmark task streams."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import aggregate,identity_readout
from prepare import protocol
from readouts import MotorProbe,identity_x,load_twin,predict,words
from representation import measures
from state_evaluate import spectrum
from state_readout import load_projected
from state_train import file_hash
from metric_train import NAMES,MetricSource,TokenPCA


@torch.inference_mode()
def evaluate(root,source,rows,twin,lang):
    ck=torch.load(root/'probes'/f'{source.name}.pt',weights_only=True,map_location='cuda');motor=MotorProbe().cuda().eval();motor.load_state_dict(ck['model']);pca=ck['pca'];small=[];pool=[];diag=[]
    for e in rows:
        y=source.encode_projected(e['x']);x=y.cpu().numpy();step=float(np.sqrt(np.mean(np.sum(np.diff(x,axis=0)**2,axis=1))));scale=torch.ones(len(e['t']),device='cuda') if source.alpha is None else torch.tensor(np.where(e['t']==0,1.,source.alpha),device='cuda');jitter=(((e['translated']-e['clean'])@source.W).norm(dim=1)*scale/step).cpu().numpy();diag.append(dict(geometry=measures(x),jitter_to_motion_1px=float(np.median(jitter[e['shift']==1])),jitter_to_motion_2px=float(np.median(jitter[e['shift']==2]))));pool.append(x[np.linspace(0,len(x)-1,6,dtype=int)].copy());small.append(dict(id=e['id'],task=e['task'],a=e['a'],v=(((y-pca['mean'])@pca['basis'])/pca['std']).clamp(-8,8)))
    records=predict(motor,small,lang,ck['am'],ck['sd']);P=np.stack(pool);x=P.reshape(-1,P.shape[-1]);iw=(P-P.mean(1,keepdims=True)).reshape(x.shape);pcaid={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in ck['identity'].items()};pcaid['readouts']={k:{f:v.cpu() if isinstance(v,torch.Tensor) else v for f,v in val.items()} for k,val in pcaid['readouts'].items()}
    return dict(episodes=[{**r,**g} for r,g in zip(records,diag)],identity=identity_readout(identity_x(source,twin),twin,pcaid),pooled=dict(all=spectrum(x-x.mean(0)),episode_centered=spectrum(iw)),probe_val_mae=ck['validation_mae'],probe_selected_step=ck['motor_step'])


def run(previous,root):
    torch.set_float32_matmul_precision('high');freeze=json.loads((root/'probe_freeze.json').read_text());assert freeze['encoder_freeze']==file_hash(root/'freeze.json') and all(file_hash(root/'probes'/f'{k}.pt')==v for k,v in freeze['weights'].items());out=root/'results';out.mkdir(exist_ok=True);pj=TokenPCA(root/'compression.pt');split,_=protocol(previous);rows=load_projected(split['unseen'],pj);twin=load_twin('test');lang=words();reports={}
    for e in rows:
        with np.load(previous/'jitter/unseen'/e['file']) as z:e.update(clean=pj(torch.from_numpy(z['clean'])),translated=pj(torch.from_numpy(z['translated'])),shift=np.max(abs(z['xy']),axis=1),t=z['t'])
    for name in NAMES:
        file=out/f'{name}.json'
        if not file.exists():
            results=evaluate(root,MetricSource(root,name,pj),rows,twin,lang);tmp=file.with_suffix('.part');tmp.write_text(json.dumps(results,allow_nan=False));tmp.replace(file)
        reports[name]=json.loads(file.read_text());print('scored',name,flush=True)
    groups={k:[v] for k,v in reports.items() if not k.startswith('rotated')};groups['rotated_noise']=[reports[k] for k in reports if k.startswith('rotated')];groups.update({k:[json.loads((previous/'results'/f'{k}.json').read_text())] for k in ['raw_dino','ema_dino','inertia_v1c','pca_anchor']});table={};by={};diff={}
    for k,v in groups.items():table[k],by[k]=aggregate(v)
    for control in groups.keys()-{'metric'}:
        diff[control]={}
        for k in by['metric']:
            delta=by['metric'][k]-by[control][k];rng=np.random.default_rng(6691);boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1);diff[control][k]=dict(paired_task_delta=float(delta.mean()),cluster95=np.percentile(boot,[2.5,97.5]).tolist())
    (out/'summary.json').write_text(json.dumps(dict(table=table,metric_minus=diff),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
