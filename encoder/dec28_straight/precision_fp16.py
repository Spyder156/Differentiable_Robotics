"""Prospectively registered same-hardware FP16 deployment comparator."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from precision_features import PrecisionCamera,grid,rows
from precision_plan import EffectReader,choose_source,format_choice,load_rows
from train import atomic,sha


def get16(camera,images):
    x=camera.inputs(torch.from_numpy(images).cuda())
    with torch.autocast('cuda',dtype=torch.float16):
        z=camera.cam.inertia.backbone(pixel_values=x).last_hidden_state
        v=torch.cat([camera.cam.cls(z[:,0]),camera.cam.grid(grid(z)).flatten(1)],1).float()
    assert torch.isfinite(v).all()
    return v


@torch.inference_mode()
def obtain(root,subset,fresh,camera):
    folder=root/'precision_physical/fp16/features';folder.mkdir(parents=True,exist_ok=True);hh=[];gg=[]
    for row,path in subset:
        ck=folder/(row['key']+'.npz')
        if not ck.exists():
            with np.load(path) as f:im=np.concatenate([f['history'],f['rgb'].reshape(-1,224,224,3)])
            z=torch.cat([get16(camera,part) for part in np.array_split(im,(len(im)+11)//12)]).cpu().numpy()
            with ck.with_suffix('.part').open('wb') as sink:np.savez(sink,native16=z)
            ck.with_suffix('.part').replace(ck)
        with np.load(ck) as f:z=f['native16']
        hh.append(z[3]);g=z[4:].reshape(7,-1,z.shape[-1]);gg.append(g[:,[3,7]] if fresh else g)
    return torch.from_numpy(np.stack(hh)).cuda(),torch.from_numpy(np.stack(gg)).cuda()


@torch.inference_mode()
def study(root):
    folder=root/'precision_physical';out=folder/'fp16';out.mkdir(exist_ok=True)
    lock=out/'protocol.json'
    spec=dict(origin='Supplement requested after static analytic translation precision result; no fresh 40-state outcome available. Original native32/nativebf results remain primary.',
        code=sha(Path(__file__)),panel=sha(folder/'protocol.json'),source='Identical 240 train/60 calibration; FP16 autocast for original DINO trunk plus scene and regional heads; return FP32 arrays. Same image, horizon and goals as the original dtype panel.',
        crossover=['native16/native16','native32/native16','native16/native32','nativebf/native16','native16/nativebf'],estimators='All original nearest-effect and inverse-action ridge settings, independently calibrated. No additional hyperparameter, matched physical score and task-unit intervals.')
    if lock.is_file():assert json.loads(lock.read_text())==spec
    else:atomic(lock,spec)
    camera=PrecisionCamera(root);source=rows(root,False);train=[r for r in source if r[0]['split']=='train'];val=[r for r in source if r[0]['split']=='validation']
    ref_rows=lambda pairs:[r for r,_ in pairs]
    ht,gt=obtain(root,train,False,camera);hv,gv=obtain(root,val,False,camera)
    readers={'native16':EffectReader(ht,gt)};fitted={'native16':choose_source(readers['native16'],hv,gv)}
    old=json.loads((folder/'fit_lock.json').read_text())
    for v in ['native32','nativebf']:
        h,g=load_rows(root,v,ref_rows(train));readers[v]=EffectReader(h,g);fitted[v]=old['fits'][v]
    freeze=out/'fit_lock.json';atomic(freeze,dict(protocol=sha(lock),fits=fitted,source_readers=sha(folder/'fit_lock.json'),
        weight_source=[r['key'] for r,_ in train],model='Deterministic empirical regression; raw source-effect bank and all inference code archived.'))
    print('Frozen',sha(freeze),flush=True)
    while not (folder/'features_fresh.json').exists():time.sleep(10)
    test=rows(root,True);h16,g16=obtain(root,test,True,camera);preds={}
    for source,infer in [('native16','native16'),('native32','native16'),('native16','native32'),('nativebf','native16'),('native16','nativebf')]:
        reader=readers[source];h,g=(h16,g16) if infer=='native16' else load_rows(root,infer,ref_rows(test),True)
        pair=source+'__'+infer;preds[pair]={}
        for name,fun in [('forward',reader.forward),('inverse',reader.invert)]:
            pars=fitted[source][name]['selected'];c=torch.stack([fun(h,g,k)[:,i] for i,k in enumerate(pars)],1)
            choices,ranks=format_choice(c);preds[pair][name]=dict(choices=choices,ranks=ranks)
    atomic(out/'choices.json',dict(fit=sha(freeze),order=[r['key'] for r,_ in test],pairs=preds))
    result={}
    for pair,v in preds.items():
        result[pair]={}
        for m,entry in v.items():
            picked=np.asarray(entry['choices']);rank=np.asarray(entry['ranks']);data=[]
            for k,(r,p) in enumerate(test):
                with np.load(p) as f:q=f['q'][:,[3,7]]
                vals=[]
                for t in range(2):
                    z=q[:,t];j=picked[k,t];eef=np.linalg.norm(1000*(z[j,:3]-z[:,:3]),axis=1);a=1000*(z[:,6]-z[:,7]);jaw=np.abs(a[j]-a)
                    vals.append([float((j==np.arange(7)).mean()),float(rank[k,t].mean()),float(eef.mean()),float(jaw.mean()),float(((eef<=3)&(jaw<=5)).mean())])
                data.append(dict(key=r['key'],suite=r['suite'],task=r['task'],results=vals))
            result[pair][m]=data
    atomic(out/'native_results.json',dict(source=sha(out/'choices.json'),paired=result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;study(a.root)

