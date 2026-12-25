"""Evaluate frozen encoders and frozen readouts on untouched task-held-out streams."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from prepare import protocol
from readouts import Source,NAMES,MotorProbe,load_demos,load_twin,identity_x,predict,words
from representation import measures
from pooled_rank import spectrum


def identity_readout(X,rows,ck):
    y=np.array([r['target'] for r in rows]);mu=ck['mean'].numpy();axes=ck['axes'].numpy();out={};xc=X-mu
    for mode,probe in ck['readouts'].items():
        x=xc if mode=='full' else (xc@axes if mode=='leading_three' else xc-(xc@axes)@axes.T);score=x@probe['weight'].numpy()+ck['bias'];pairs={}
        for i,r in enumerate(rows):
            init,rep=r['id'].split('_s');pairs.setdefault((init,int(rep)//2),[]).append(i)
        both=0;ordered=[]
        for idx in pairs.values():
            if len(idx)==2 and y[idx[0]]!=y[idx[1]]:
                w=idx[int(y[idx[1]]==1)];r=idx[int(y[idx[0]]==1)];both+=int(score[w]>=0 and score[r]<0);ordered.append(float(score[w]>score[r])+.5*float(score[w]==score[r]))
        out[mode]=dict(correct=int(np.sum((score>=0)==y)),n=len(y),pair_order=float(np.mean(ordered)),pairs_both=both,pairs=len(ordered),val_accuracy=probe['validation_accuracy'])
    return out


@torch.inference_mode()
def test_source(root,name,data,twin,lang):
    src=Source(root,name);ck=torch.load(root/'probes'/f'{name}.pt',map_location='cpu',weights_only=True);pca={k:v.cuda() for k,v in ck['pca'].items()};motor=MotorProbe().cuda().eval();motor.load_state_dict(ck['model']);light=[];extra=[];pooled=[]
    for e in data:
        y=src.encode(e['raw'],e['inertia']);n=len(y);xn=y.cpu().numpy();geom=measures(xn);speed=np.linalg.norm(np.diff(xn,axis=0),axis=1);scale=float(np.sqrt(np.mean(speed**2)));feature=(y-pca['mean'])@pca['basis']/pca['std'];light.append(dict(v=feature.clamp(-8,8),task=e['task'],id=e['id'],a=e['a']))
        pooled.append(xn[np.linspace(0,n-1,6,dtype=int)].copy())
        with np.load(root/'jitter/unseen'/e['file']) as v:
            raw=torch.from_numpy(v['clean']);shift=torch.from_numpy(v['translated']);t=v['t'];offset=np.max(abs(v['xy']),axis=1)
            if name=='ema_dino':
                # Perturb a single input frame while retaining its true prior observation history.
                discrepancy=(shift.cuda().float()-raw.cuda().float())*torch.tensor(np.where(t==0,1.,.25),device='cuda',dtype=torch.float32)[:,None]
            else:discrepancy=src.encode(shift,torch.from_numpy(v['inertia_translated']))-src.encode(raw,torch.from_numpy(v['inertia_clean']))
        j=discrepancy.norm(dim=1).cpu().numpy()/max(scale,1.e-8);extra.append(dict(geometry=geom,jitter_to_motion_1px=float(np.median(j[offset==1])),jitter_to_motion_2px=float(np.median(j[offset==2]))))
    rows=predict(motor,light,lang,ck['am'].cuda(),ck['sd'].cuda());records=[{**r,**x} for r,x in zip(rows,extra)];arr=np.stack(pooled);allx=arr.reshape(-1,arr.shape[-1]);within=(arr-arr.mean(1,keepdims=True)).reshape(allx.shape)
    return dict(episodes=records,identity=identity_readout(identity_x(src,twin),twin,ck['identity']),pooled=dict(all=spectrum(allx-allx.mean(0)),episode_centered=spectrum(within)),probe_val_mae=ck['validation_mae'],probe_selected_step=ck['motor_step'])


def aggregate(seeds):
    params=['mae','mae_xyz','grip','jitter_to_motion_1px','jitter_to_motion_2px','median_full_dim_turn_deg','top3_variance','participation_ratio'];out={};bytask={};arrays={};ref=seeds[0]['episodes'];tasks=np.array([r['task'] for r in ref]);frames=np.array([r['frames'] for r in ref]);weights=lambda v,w:np.average(v,weights=w)
    for param in params:
        val=np.array([[e[param] if param in e else e['geometry'][param] for e in s['episodes']] for s in seeds]).mean(0);arrays[param]=val
        if param in ('mae','mae_xyz','grip'):
            out[param]=float(weights(val,frames));bytask[param]=np.array([weights(val[tasks==t],frames[tasks==t]) for t in np.unique(tasks)])
        else:
            out[param]=float(np.median(val));bytask[param]=np.array([np.median(val[tasks==t]) for t in np.unique(tasks)])
    out['color']={mode:{metric:float(np.mean([s['identity'][mode][metric] for s in seeds])) for metric in ('correct','pairs_both','pair_order')} for mode in ('full','leading_three','complement')};out['pooled_top3']=float(np.mean([s['pooled']['all']['top3_variance'] for s in seeds]));out['episodes']=len(ref);out['frames']=int(frames.sum());out['task_count']=len(set(tasks));return out,bytask


def main(root):
    freeze=json.loads((root/'freeze.json').read_text());probes=json.loads((root/'probe_freeze.json').read_text());assert probes['encoder_freeze_sha256']==sha256((root/'freeze.json').read_bytes()).hexdigest()
    for file,checksum in freeze['models'].items():assert sha256((root/'models'/file).read_bytes()).hexdigest()==checksum
    for name,checksum in probes['readouts'].items():assert sha256((root/'probes'/f'{name}.pt').read_bytes()).hexdigest()==checksum
    split,_=protocol(root);data=load_demos(split['unseen']);twin=load_twin('test');lang=words();out=root/'results';out.mkdir(exist_ok=True);results={};torch.set_float32_matmul_precision('high')
    for name in NAMES:
        path=out/f'{name}.json'
        if not path.exists():
            report=test_source(root,name,data,twin,lang);tmp=path.with_suffix('.part');tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(path);print('scored',name,flush=True)
        results[name]=json.loads(path.read_text())
    groups={n:[results[n]] for n in NAMES[:4]};groups.update({name:[results[f'{name}_s{s}'] for s in (11,22,33)] for name in ('relation','no_relation')});table={};by={}
    for name,v in groups.items():table[name],by[name]=aggregate(v)
    delta={};rng=np.random.default_rng(31291)
    for ref in ['raw_dino','ema_dino','inertia_v1c','pca_anchor','no_relation']:
        outdiff={}
        for metric in by['relation']:
            d=by['relation'][metric]-by[ref][metric];boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);outdiff[metric]={'task_macro_difference':float(d.mean()),'task_cluster95':np.percentile(boot,[2.5,97.5]).tolist()}
        delta['relation_minus_'+ref]=outdiff
    (out/'summary.json').write_text(json.dumps(dict(freeze=freeze['utc'],probe_freeze=probes['utc'],table=table,paired_task=delta),indent=2));print('finished',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
