"""Export an actual held-out episode, regional feature maps and train-fitted PC trajectories."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from straight_runtime import VisualStream
from train import atomic,sha


def jpg(x):
    buf=io.BytesIO();Image.fromarray(x).save(buf,format='JPEG',quality=84);return base64.b64encode(buf.getvalue()).decode()


def pca(arr):
    mu=arr.mean(0);v=arr-mu;ev,U=np.linalg.eigh(v.T@v/len(v));b=U[:,-3:][:,::-1].copy()
    for j in range(3):
        if b[np.argmax(np.abs(b[:,j])),j]<0:b[:,j]*=-1
    return mu,b


def ema(x):
    out=[x[0]]
    for row in x[1:]:out.append(.25*row+.75*out[-1])
    return np.stack(out)


def run(root,data,rgbdir):
    splits=json.loads((data/'design.json').read_text())['splits'];e=sorted(splits['unseen'],key=lambda r:(r['task'],r['id']))[0]
    raw=np.load(data/'episodes'/e['file']);idx=next(r for r in json.loads((rgbdir/'index.json').read_text()) if r['ep']==e['id'])
    framefile=rgbdir/'all_img.npy'
    with framefile.open('rb') as ff:
        v=np.lib.format.read_magic(ff);shape,fortran,dtype=np.lib.format._read_array_header(ff,v);offset=ff.tell()
    start=offset+idx['start']*224*224*3
    rgb=np.memmap(framefile,dtype='uint8',shape=(idx['T'],224,224,3),offset=start,mode='r')
    assert len(rgb)==len(raw['a'])
    ids=np.arange(len(rgb))[::2]
    taskinfo=json.loads(Path('/workspace/aktok/tasks.json').read_text());models={}
    for name,source,path in [('DINO','raw',None),('DINO EMA','ema',None),('INERTIA v1c','inertia',None),('INERTIA v1c · native metric','inertia_native',None),('JEPA prediction','raw',root/'guarded/models/small_prediction_11.pt'),('Straightened with mild guard','raw',root/'models/small_straight_11.pt'),('Straightened with covariance guard','raw',root/'guarded/models/small_straight_11.pt'),('Spatial transport JEPA','raw',root/'transport/models/transport_11.pt')]:
        stream=VisualStream(path,data/'projections.npz')
        def convert(x):
            a=x['inertia' if source.startswith('inertia') else 'raw']
            if source=='ema':a=ema(a.astype('float32'))
            if source=='inertia_native':
                from metric_runtime import inverse_whitening
                a=a.astype('float32')*inverse_whitening(data/'projections.npz','inertia',global_normalize=False).numpy()
            with torch.inference_mode():return stream.from_cells(a).cpu().numpy()
        bank=[]
        for task in sorted({r['task'] for r in splits['train']}):
            group=sorted((r for r in splits['train'] if r['task']==task),key=lambda r:r['id'])[:3]
            for ep in group:
                with np.load(data/'episodes'/ep['file']) as f:bank.append(convert(f)[::6])
        tx=np.concatenate(bank);sx=convert(raw);scene=sx[:,0];center,basis=pca(tx[:,0]);curve=(scene-center)@basis
        pm,pb=pca(tx[:,1:].reshape(-1,32));patch=(sx[:,1:]-pm)@pb
        lo,hi=np.percentile((tx[:,1:].reshape(-1,32)-pm)@pb,[3,97],axis=0)
        colors=np.clip((patch-lo)/np.maximum(1e-6,hi-lo),0,1)
        v=scene[1:]-scene[:-1];den=np.linalg.norm(v[:-1],axis=1)*np.linalg.norm(v[1:],axis=1)
        turn=1-(v[:-1]*v[1:]).sum(1)/np.maximum(1e-12,den)
        eigen=np.linalg.eigvalsh(np.cov(scene.T)).clip(0);rank=eigen.sum()**2/(eigen**2).sum()
        models[name]=dict(pc=curve[ids].round(4).tolist(),color=(255*colors[ids]).astype('uint8').tolist(),rank=float(rank),turn=float(turn.mean()),top3=float(eigen[-3:].sum()/eigen.sum()),rms=float(np.mean(v*v)**.5),model=sha(path) if path else name)
    packet=dict(id=e['id'],instruction=taskinfo[str(e['task'])],source='First held-out episode sorted by task ID and demonstration ID. Every second frame shown; all full-rate observations used to calculate velocity, curvature and PCA energy. Each model has separate source-only PCA axes and common color quantiles (3–97%) fit to 3 demonstrations per source task.',frames=ids.tolist(),images=[jpg(rgb[t]) for t in ids],eef=raw['q'][ids,:3].round(5).tolist(),aperture=(1000*(raw['q'][ids,6]-raw['q'][ids,7])).round(1).tolist(),models=models)
    atomic(root/'example.json',packet);print('example',e['id'],len(ids),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('rgbdir',type=Path);a=p.parse_args();run(a.root,a.data,a.rgbdir)

