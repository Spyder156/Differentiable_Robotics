"""Secondary characterization of five-view local camera tangents on recorded native scenes."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from grasp_state import Features
from physical_score import pixels, classifier
from prepare import translated
from state_train import file_hash
from metric_train import TokenPCA

CARDINAL=[(1,0),(-1,0),(0,1),(0,-1)]
DIAGONAL=[(.6,.8),(-.6,.8),(.6,-.8),(-.6,-.8)]
SOURCES=('single','global_metric','five_view_mean','local_tangent','rotated_tangent')
KINDS=('cardinal','diagonal','roll')


def warp(x,dx=0.,dy=0.,roll=0.):
    if not roll and float(dx).is_integer() and float(dy).is_integer():return translated(x,int(dx),int(dy))
    pad=6;h,w=x.shape[:2];im=Image.fromarray(np.pad(x,((pad,pad),(pad,pad),(0,0)),mode='reflect'))
    if roll:out=im.rotate(roll,resample=Image.Resampling.BILINEAR,expand=False)
    else:out=im.transform(im.size,Image.Transform.AFFINE,(1,0,-dx,0,1,-dy),resample=Image.Resampling.BILINEAR)
    return np.asarray(out)[pad:pad+h,pad:pad+w]


def tangent_path(views,rotation=None):
    x=views[...,0,:];tangent=torch.stack(((views[...,1,:]-views[...,2,:])*.5,(views[...,3,:]-views[...,4,:])*.5),dim=-1)
    if rotation is not None:tangent=rotation@tangent
    B=.5*(tangent[:,1:]+tangent[:,:-1]);Bt=B.transpose(-1,-2);gram=Bt@B;eye=torch.eye(2,device=x.device);reg=.05*gram.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).unsqueeze(-1).clamp_min(1e-6);d=(x[:,1:]-x[:,:-1])[...,None];coeff=torch.linalg.solve(gram+reg*eye,Bt@d);residual=(d-B@coeff).squeeze(-1);return torch.cat((x[:,:1],x[:,:1]+residual.cumsum(1)),1)


@torch.inference_mode()
def source_streams(path,net,project,W,W_metric,Q):
    with np.load(path) as f:
        hist=f['history'];hold=f['hold'];posts=[hold,f['close'],f['translate']]
    alt=[[warp(im,dx,dy) for im in hold] for dx,dy in CARDINAL+DIAGONAL];alt.extend([[warp(im,roll=deg) for im in hold] for deg in [-.30,.30]]);posts+=list(map(np.stack,alt));H=len(hist);T=len(hold);frames=np.concatenate((hist,*posts));encoded=[];start=time.monotonic()
    for i in range(0,len(frames),4):
        images=[view for fr in frames[i:i+4] for view in [fr,*[warp(fr,dx,dy) for dx,dy in CARDINAL]]];encoded.append(project(pixels(net,np.stack(images))).reshape(-1,5,W.shape[0]))
    read=torch.cat(encoded);torch.cuda.synchronize();elapsed=time.monotonic()-start;branches=len(posts);full=torch.cat((read[:H][None].expand(branches,-1,-1,-1),read[H:].reshape(branches,T,5,-1)),1);v=full@W
    streams={'single':v[:,:,0],'global_metric':full[:,:,0]@W_metric,'five_view_mean':v.mean(2),'local_tangent':tangent_path(v),'rotated_tangent':tangent_path(v,Q)};ids=[H,H+2,H+7];out={}
    for name,z in streams.items():
        last=z[:,ids];relative=last-z[:1,H-1:H];event=(last[1:3]-last[:1]).norm(dim=-1);counts=[4,4,2];j=3
        for typ,n in zip(KINDS,counts):
            nuisance=(last[j:j+n]-last[:1]).norm(dim=-1);m=np.median(nuisance.cpu().numpy(),axis=0);ix=[0,1,2,*range(j,j+n)];out[(name,typ)]=dict(delta=relative[ix].cpu().numpy(),ratios=event.cpu().numpy()/m.clip(1e-8));j+=n
    return out,dict(input_frames=len(frames),image_encoder_views=len(frames)*5,elapsed_s=elapsed)


def assess(rows,readouts):
    table={};pairs={};trace={};tasks=np.array([r[0] for r in rows]);gr=np.unique(tasks)
    for name in SOURCES:
        for kind in KINDS:
            k=(name,kind);mu,W=readouts[kind][name];ratios=np.stack([r[1][k]['ratios'] for r in rows]);pred=np.stack([np.argmax((r[1][k]['delta'][:,-1]-mu)@W,axis=1) for r in rows]);truth=[0,1,2]+[0]*(pred.shape[1]-3);recall=np.stack([(pred[:,np.array(truth)==c]==c).mean(1) for c in range(3)],axis=1);key=name+'_'+kind;table[key]=dict(median_ratio=np.median(ratios,axis=0).tolist(),balanced_accuracy=float(recall.mean()),class_recall=recall.mean(0).tolist());trace[key]=np.stack([np.r_[np.median(ratios[tasks==t,:,2],axis=0),recall[tasks==t].mean()] for t in gr])
    for kind in KINDS:
        for ref in ['single','global_metric','five_view_mean','rotated_tangent']:
            key=kind+'_minus_'+ref;d=trace['local_tangent_'+kind]-trace[ref+'_'+kind];rng=np.random.default_rng(1591);bs=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);pairs[key]=dict(labels=['jaw_at8','arm_at8','decoder_accuracy'],paired_macro=d.mean(0).tolist(),cluster95=np.percentile(bs,[2.5,97.5],axis=0).T.tolist())
    return dict(table=table,paired=pairs,scene_pairs=len(rows),task_groups=len(gr))


def fit_general(xs):
    arm_count=xs[0]['delta'].shape[0]
    if arm_count==7:return classifier(xs)
    n0=arm_count-2;X=np.concatenate([r['delta'][:,-1] for r in xs]).astype(np.float64);y=np.tile([0,1,2]+[0]*(arm_count-3),len(xs));w=np.where(y==0,1/n0,1.);w/=w.mean();mu=np.average(X,axis=0,weights=w);X=(X-mu)*np.sqrt(w)[:,None];Y=(np.eye(3)[y]-1/3)*np.sqrt(w)[:,None];scale=np.mean(np.sum(X*X,axis=1)).clip(1e-12,None);return mu,X.T@np.linalg.solve(X@X.T/scale+.1*np.eye(len(X)),Y)/scale


def run(metric,state):
    out=metric/'orbit';out.mkdir(exist_ok=True);plan=dict(inputs='Exactly the already archived 16 original calibration, 16 previously studied test, and 16 past global-metric replication scenes. No new physics. All task identities previously inspected; all results exploratory.',runtime='Five DINO evaluations per camera tick: original and four cardinal one-pixel shifts. Use half positive-minus-negative differences as two local nuisance slopes. Estimate consecutive-frame delta after subtracting component in averaged previous/current slopes. Ridge 5% of mean slope Gram trace; initial state single raw feature. Control uses exact same bank averaged or rotates slopes into random directions.',assay='Stationary and native jaw/lateral-arm branches against persistent cardinal one-pixel shifts, new fractional (±.6,±.8) shifts, and image-plane ±.30-degree rolls. Fractional and rotational images use bilinear interpolation on reflected borders; they are camera-plane transformations of real RGB, not a rerendered camera. Report each separately. Classifier trained on original calibration scene/init groups only, same fixed penalty across methods.',primary='Same-cost tangent vs five-view average on fractional translation at final tick, final native eval scene group. Cardinal directions are explicitly built into the algorithm and results on them alone are circular evidence.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2));torch.set_float32_matmul_precision('highest');pj=TokenPCA(metric/'compression.pt');ck=torch.load(metric/'metric.pt',weights_only=True,map_location='cuda');W=ck['weights']['pca192'];WM=ck['weights']['metric'];torch.manual_seed(9221);Q,_=torch.linalg.qr(torch.randn(192,192,device='cuda'));net=Features().cuda().eval();source=[('calibration',state/'physical/episodes'),('test',state/'physical/episodes'),('fresh',metric/'physical/fresh/episodes')];fits={};timing=[]
    for split,folder in source:
        rows=[]
        for p in sorted(folder.glob(f'{split}_*.npz')):
            v,c=source_streams(p,net,pj,W,WM,Q);timing.append(c);_,suite,task,ini=p.stem.split('_');rows.append((suite+'_'+task,v));print('orbit',p.stem,flush=True)
        assert len(rows)==16
        if split=='calibration':
            for kind in KINDS:
                fits[kind]={name:fit_general([r[1][(name,kind)] for r in rows]) for name in SOURCES}
                for name,(mu,w) in fits[kind].items():np.savez_compressed(out/f'{name}_{kind}.npz',mean=mu,weight=w)
            (out/'readout_lock.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),plan=file_hash(out/'plan.json'),weights={p.name:file_hash(p) for p in out.glob('*.npz')}),indent=2))
        report=assess(rows,fits);(out/f'{split}.json').write_text(json.dumps(report,indent=2))
    secs=sum(r['elapsed_s'] for r in timing);logical=sum(r['input_frames'] for r in timing);(out/'cost.json').write_text(json.dumps(dict(native_sim_steps_added=0,unique_stream_frames_before_orbit=logical,logical_image_views=5*logical,measured_batched_extraction_s=secs,batch_views=20,logical_views_per_second=5*logical/secs,hardware=torch.cuda.get_device_name()),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metric',type=Path);p.add_argument('state',type=Path);a=p.parse_args();run(a.metric,a.state)
