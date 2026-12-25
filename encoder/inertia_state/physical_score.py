"""Measure visually observed physical changes against equal-duration true camera translations."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import torch
from grasp_state import Features
from prepare import DATA,translated
from readouts import Source
from state_readout import StateSource,source_names
from state_train import Projector,file_hash

DIRECTIONS=[(1,0),(-1,0),(0,1),(0,-1)]
ARMS=['hold','close','translate']+[f'shift{i}' for i in range(4)]
TIMES=[1,3,8]


@torch.inference_mode()
def pixels(model,images):
    out=[]
    for chunk in np.array_split(images,(len(images)+11)//12):
        x=torch.as_tensor(chunk.copy(),device='cuda').permute(0,3,1,2).float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.autocast('cuda',dtype=torch.bfloat16):out.append(model(x).float())
    return torch.cat(out)


@torch.inference_mode()
def feature_scene(path,previous,projector,models,sources):
    with np.load(path) as f:
        prefix=f['history'];posts=[f[k] for k in ARMS[:3]];q0=f['hold_q'];physical={}
        for k in ARMS[1:3]:
            q=f[k+'_q'];dpos=1000*np.linalg.norm(q[:,:3]-q0[:,:3],axis=1);jaw=1000*abs((q[:,6]-q[:,7])-(q0[:,6]-q0[:,7]));physical[k]=dict(ee_mm=dpos.tolist(),jaw_mm=jaw.tolist())
        for dx,dy in DIRECTIONS:posts.append(np.stack([translated(x,dx,dy) for x in posts[0]]))
        images=np.concatenate([prefix,*posts],axis=0);H=len(prefix);T=len(posts[0]);data={};rows={}
        for label,model in models.items():
            x=pixels(model,images);hist=x[:H];tail=x[H:].reshape(len(posts),T,-1);data[label]=torch.cat((hist[None].expand(len(posts),-1,-1),tail),1)
        base=projector(data['raw'].flatten(0,1)).reshape(len(posts),H+T,-1)
        for name,source in sources.items():
            if isinstance(source,StateSource):
                def run(v):return source.encode_projected(v)
                raw=base
            else:
                raw=data['inertia' if name=='inertia_v1c' else 'raw'];run=lambda v:source.encode(v,v)
            seq=torch.stack([run(s) for s in raw]);idx=[H+k-1 for k in TIMES];relative=seq[:,idx]-seq[:1,H-1:H];events=(seq[1:3,idx]-seq[0,idx]).norm(dim=-1);nuisance=(seq[3:,idx]-seq[:1,idx]).norm(dim=-1);imp=[]
            for step,t in zip(TIMES,idx):
                # Isolated translation changes exactly the timestamp under comparison.
                measures=[]
                for d in range(4):
                    inp=raw[0,:t+1].clone();inp[-1]=raw[3+d,t];measures.append((run(inp)[-1]-seq[0,t]).norm())
                imp.append(torch.stack(measures))
            imp=torch.stack(imp,1);rows[name]=dict(delta=relative.cpu().numpy(),event=events.cpu().numpy(),noise=nuisance.cpu().numpy(),impulse=imp.cpu().numpy())
        return rows,physical


def classifier(train):
    # Balanced three-class least squares using a dual system with the same ridge schedule for all representations.
    # One example per observation stream, tick eight for the decision; classes are stationary, jaw, translation.
    X=np.concatenate([r['delta'][:,-1] for r in train]).astype(np.float64);y=np.tile([0,1,2,0,0,0,0],len(train));w=np.array([1/5 if i==0 else 1. for i in y]);w=w/w.mean();mu=np.average(X,axis=0,weights=w);X=X-mu;Y=np.eye(3)[y]-1/3;X*=np.sqrt(w)[:,None];Y*=np.sqrt(w)[:,None];scale=np.mean(np.sum(X*X,axis=1)).clip(1.e-12,None);weight=X.T@np.linalg.solve(X@X.T/scale+.1*np.eye(len(X)),Y)/scale
    return mu,weight


def assess(entries,tools,tag):
    stats={};details=[]
    for row in entries:
        rr=dict(key=row['key'],task=row['task'],physical=row['physical'],methods={})
        for name,v in row['rows'].items():
            mu,W=tools[name];y=(v['delta'][:,-1]-mu)@W;pred=np.argmax(y,axis=1);mnoise=np.median(v['noise'],axis=0);imp=np.median(v['impulse'],axis=0);ratio=v['event']/mnoise.clip(1e-10);rr['methods'][name]=dict(ratio=ratio.tolist(),ratio_to_single_frame=(v['event']/imp.clip(1e-10)).tolist(),event=v['event'].tolist(),nuisance=mnoise.tolist(),class_pred=pred.tolist())
        details.append(rr)
    for name in tools:
        vals=[];allpred=[]
        for row in details:
            vv=row['methods'][name];vals.append(vv['ratio']);allpred.append(vv['class_pred'])
        x=np.array(vals);pred=np.array(allpred);truth=np.broadcast_to([0,1,2,0,0,0,0],pred.shape);class_acc=[float(np.mean(pred[truth==c]==c)) for c in range(3)];stats[name]=dict(median_ratio=np.median(x,axis=0).tolist(),physical_larger=(x>1).sum(axis=0).tolist(),class_accuracy=class_acc,balanced_accuracy=float(np.mean(class_acc)),n=len(x))
    return dict(split=tag,methods=stats,scenes=details)


def run(previous,root):
    parent=root/'physical';allfiles=json.loads((parent/'complete.json').read_text())['files'];out=parent/'analysis';out.mkdir(exist_ok=True);models={'raw':Features().cuda().eval(),'inertia':Features(DATA/'encoder_v1c/encoder_v1c_step6000.pt').cuda().eval()};projector=Projector(root/'projection.pt');sources={k:Source(previous,k) for k in ['raw_dino','ema_dino','inertia_v1c','relation_s11']};sources.update({k:StateSource(root,k,projector) for k in source_names() if not k.startswith('ema_bandwidth_s') or k.endswith('11')});tools={}
    params=dict(measure='same-prefix full-state response relative to median four-direction sustained real-pixel nuisance',event_names=['jaw_close','translate'],ticks=TIMES,image_input='224 rotated LIBERO, 1 pixel shift after resize',classifier='Frozen calibration ridge 0.1, balanced stationary-vs-close-vs-translate, eight ticks; class 0 includes genuine hold and four shifts, 16 calibrating init/task pairs. Uses differences from shared pre-event visual state; all 16 disjoint init/task test pairs.')
    (out/'plan.json').write_text(json.dumps(params,indent=2));torch.set_float32_matmul_precision('high')
    for split in ['calibration','test']:
        entries=[]
        if split=='test':assert (out/'freeze.json').exists()
        for key,checksum in sorted(allfiles.items()):
            if not key.startswith(split+'_'):continue
            path=parent/'episodes'/key;assert file_hash(path)==checksum;rows,physical=feature_scene(path,previous,projector,models,sources);_,suite,task,init=path.stem.split('_');entries.append(dict(key=path.stem,task=f'{suite}_{task}',rows=rows,physical=physical));print('features',key,flush=True)
        if split=='calibration':
            for name in sources:tools[name]=classifier([e['rows'][name] for e in entries]);np.savez_compressed(out/f'{name}.npz',mean=tools[name][0],weight=tools[name][1])
            (out/'freeze.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),study_plan=file_hash(parent/'plan.json'),scoring_plan=file_hash(out/'plan.json'),sources={k:file_hash(out/f'{k}.npz') for k in sources}),indent=2))
        report=assess(entries,tools,split);(out/f'{split}.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.root)
