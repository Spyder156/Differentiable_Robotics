"""Independent task-level probes on the same actual RGB windows for each pixel endpoint."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from pixel_camera import PixelCamera
from straight_model import World
from train import atomic,sha


@torch.inference_mode()
def features(root,data,store,ckfile):
    camera=PixelCamera(root/'dino',data/'projections.npz').cuda().load_continuation(ckfile)
    ck=torch.load(ckfile,weights_only=True,map_location='cuda');net=World().cuda().eval();net.load_state_dict(ck['world'])
    norm=ck['action_norm'];rows=json.loads((root/'pixel/windows.json').read_text())['windows']
    banks={};metadata=[]
    for i,row in enumerate(rows):
        hs=np.load(store/f'w{i:05d}.npy')
        h=torch.from_numpy(hs).cuda();z=net.encoder(camera.cells(h))
        path=data/'episodes'/row['file'];start=row['t'];sl=slice(start,start+28)
        with np.load(path) as f:
            q=torch.tensor(f['q'][sl],device='cuda');a=torch.tensor(f['a'][sl],device='cuda')
        ix=torch.arange(1,24,4,device='cuda')
        x=torch.cat([z[ix].flatten(1),(z[ix]-z[ix-1]).flatten(1)],1).cpu().numpy()
        y=torch.cat([q[ix],a[ix],q[ix+4]-q[ix],(a[ix]+a[ix+1]+a[ix+2]+a[ix+3])/4],1).cpu().numpy()
        bank=banks.setdefault(row['split'],dict(x=[],y=[],task=[]))
        bank['x'].append(x);bank['y'].append(y);bank['task'].extend([row['task']]*len(x))
        if row['split']=='unseen':
            g=z[:,0];v=g[1:]-g[:-1];turn=1-torch.nn.functional.cosine_similarity(v[1:],v[:-1],dim=-1).mean()
            ev=torch.linalg.eigvalsh(torch.cov(g.T)).clamp_min(0);rank=ev.sum().square()/ev.square().sum().clamp_min(1e-10)
            predmetrics=[]
            for stride in (1,4):
                ticks=torch.arange(7,device='cuda')*stride
                cm=a.new_zeros(6,4,7)
                for j in range(6):cm[j,:stride]=(a[ticks[j]:ticks[j]+stride]-norm[0])/norm[1]
                cmd=torch.cat([cm.reshape(6,28),a.new_full((6,1),stride/4)],1)[None]
                zz=z[ticks][None];pred=net.predict(zz,cmd);hold=zz[:,3:4]
                predmetrics.extend([float((pred[:,-1]-zz[:,-1]).square().mean()),float((hold[:,0]-zz[:,-1]).square().mean())])
            metadata.append(dict(task=row['task'],id=row['id'],values=[float(turn),float(rank),*predmetrics]))
    for key,bank in banks.items():
        for name in ('x','y'):bank[name]=torch.from_numpy(np.concatenate(bank[name])).cuda()
        bank['task']=np.asarray(bank['task'])
    return banks,metadata


def run(root,data,store,checkpoint):
    out=root/'pixel/holdout';out.mkdir(exist_ok=True);name=checkpoint.stem;dest=out/(name+'.json')
    if dest.exists():return
    banks,meta=features(root,data,store,checkpoint);b=banks['train'];x,y=b['x'],b['y']
    mu=x.mean(0);sd=x.std(0).clamp_min(1e-4);ym=y.mean(0);ys=y.std(0).clamp_min(1e-4)
    tx=(x-mu)/sd;ty=(y-ym)/ys;cov=tx.T@tx/len(tx);cross=tx.T@ty/len(tx)
    val=banks['validation'];vx=(val['x']-mu)/sd;vy=(val['y']-ym)/ys
    groups=[slice(0,8),slice(8,15),slice(15,23),slice(23,30)];scores=[];fits=[];alphas=[.0001,.001,.01,.1]
    for alpha in alphas:
        w=torch.linalg.solve(cov+alpha*torch.eye(len(cov),device='cuda'),cross);e=(vx@w-vy).abs().mean(0)
        scores.append(float(torch.stack([e[g].mean() for g in groups]).mean()));fits.append(w)
    best=int(np.argmin(scores));freeze=out/(name+'_probe_lock.json')
    atomic(freeze,dict(checkpoint=sha(checkpoint),alpha=alphas[best],validation=scores,visual_manifest=sha(root/'pixel/windows.json'),probe_code=sha(Path(__file__)),train_frames=len(tx),validation_frames=len(vx)))
    test=banks['unseen'];err=(((test['x']-mu)/sd)@fits[best]-(test['y']-ym)/ys).abs();tasks=np.unique(test['task']);metrics=[]
    for t in tasks:
        e=err[test['task']==t].mean(0);v=np.mean([z['values'] for z in meta if z['task']==t],0)
        metrics.append([*[float(e[g].mean()) for g in groups],float((e*ys)[8:15].mean()),v[0],v[1],v[2]/max(v[3],1e-9),v[4]/max(v[5],1e-9)])
    vals=np.array(metrics);boot=vals[np.random.default_rng(51833).integers(len(vals),size=(10000,len(vals)))].mean(1)
    atomic(dest,dict(freeze=sha(freeze),tasks=tasks.tolist(),columns=['state nMAE','command nMAE','4-tick state-change nMAE','four-command mean nMAE','native command MAE','global signed turn','global rank on 28-frame window','3-tick forecast/persistence','12-tick forecast/persistence'],task_means=metrics,macro=vals.mean(0).tolist(),interval=np.percentile(boot,[2.5,97.5],axis=0).tolist(),heldout_frames=len(err),heldout_windows=len(meta)))
    print(name,vals.mean(0).round(4).tolist(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('store',type=Path);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    while True:
        receipts=sorted((a.root/'pixel/models').glob('*.json'))
        for r in receipts:
            path=r.with_suffix('.pt');assert sha(path)==json.loads(r.read_text())['sha256'];run(a.root,a.data,a.store,path)
        if len(receipts)==12:break
        time.sleep(25)

