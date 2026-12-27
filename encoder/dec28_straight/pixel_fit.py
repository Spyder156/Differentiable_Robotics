"""Matched prediction and velocity losses with frozen or trainable DINO final block."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from guarded import moment_distance
from pixel_camera import PixelCamera
from straight_model import World,curvature,guards
from train import sha,atomic


class Windows:
    def __init__(self,rows,base,store):
        self.lookup={};self.store=store;self.parts={}
        for i,row in enumerate(rows):
            self.parts.setdefault(row['split'],[]).append(i)
            with np.load(base/'episodes'/row['file']) as f:
                t=row['t'];self.lookup[i]=(f['raw'][t:t+28],f['a'][t:t+28],row['id'])
    def batch(self,part,rng,n,norm):
        rows=rng.choice(self.parts[part],n,replace=True);hh=[];xx=[];aa=[];eps=[]
        for row in rows:
            x,a,ep=self.lookup[row];stride=int(rng.choice([1,4]));t=int(rng.integers(0,28-6*stride));ticks=t+stride*np.arange(7)
            mmap=np.load(self.store/f'w{row:05d}.npy',mmap_mode='r')
            hh.append(mmap[ticks]);xx.append(x[ticks]);eps.append(ep)
            cmd=np.zeros((6,4,7),np.float32)
            for k in range(6):
                cmd[k,:stride]=(a[ticks[k]:ticks[k]+stride]-norm[0])/norm[1]
            aa.append(np.c_[cmd.reshape(6,28),np.full(6,stride/4,dtype='float32')])
        def gpu(arr):return torch.from_numpy(np.stack(arr)).cuda()
        return gpu(hh),gpu(xx).float(),gpu(aa),eps


def forward(camera,net,h,x,a):
    b,len_t=h.shape[:2]
    cells=camera.cells(h.flatten(0,1)).reshape(b,len_t,17,32)
    z=net.encoder(cells);pred=net.predict(z,a);scene=z[:,:,0,:32];target=x[:,:,0]
    forecast=F.mse_loss(pred,z[:,4:].detach())
    turn=curvature(scene)
    anchor=guards(z,x)+.3*(moment_distance(scene,target)+moment_distance(scene.diff(dim=1),target.diff(dim=1)))
    return forecast,turn,anchor,z,pred


@torch.no_grad()
def assess(dataset,camera,net,part,norm,n=40):
    eval_rng=np.random.default_rng(21635 if part=='validation' else 21677);report=[]
    for _ in range(n):
        h,x,a,_=dataset.batch(part,eval_rng,4,norm);pred,turn,guard,z,_=forward(camera,net,h,x,a)
        g=z[:,:,0].reshape(-1,32);sv=torch.linalg.eigvalsh(torch.cov(g.T)).clamp_min(0.)
        ps=(z[:,4:]-z[:,3:4]).square().mean()
        report.append([float(pred),float(turn),float(guard),float(sv.sum().square()/sv.square().sum()),float(ps)])
    return np.array(report).mean(0).tolist()


def run(root,store,steps,seeds,modes):
    out=root/'pixel';models=out/'models';models.mkdir(exist_ok=True)
    rows=json.loads((out/'windows.json').read_text())['windows'];data=root/'data'
    spec=dict(weights=['prediction','straight'],adapt=['frozen','lastblock'],seeds=[11,22,33],steps=steps,source_windows=sha(out/'windows.json'),batch=4,observations_per_batch=28,lambda_straight=.35,guard=.3,
              initialization='Each of four arms for a seed starts from the SAME source-trained guarded/prediction encoder and world. Batch-ordered matching within seed. Unchanged first eleven DINO blocks cached exactly on recorded RGB. Last visual transformer block + output layernorm unfrozen in adapted condition; same representation and predictor train in both.',training_file=sha(Path(__file__)),camera_file=sha(Path(__file__).with_name('pixel_camera.py')))
    lock=out/'training.json'
    if lock.exists():assert json.loads(lock.read_text())==spec
    else:atomic(lock,spec)
    while not (out/'cache_receipt.json').exists():time.sleep(10)
    bank=Windows(rows,data,store)
    for seed in seeds:
        warm=root/'guarded/models'/f'small_prediction_{seed}.pt'
        ck=torch.load(warm,map_location='cuda',weights_only=True)
        norm=tuple(x.cpu().numpy() for x in ck['action_norm'])
        for kind in modes:
            for name,weight in [('prediction',0.),('straight',.35)]:
                key=f'{kind}_{name}_{seed}';path=models/(key+'.pt');receipt=models/(key+'.json')
                if receipt.exists():assert sha(path)==json.loads(receipt.read_text())['sha256'];continue
                torch.manual_seed(seed);rng=np.random.default_rng(seed+5781)
                camera=PixelCamera(root/'dino',data/'projections.npz').cuda().eval()
                net=World(False).cuda();net.load_state_dict(ck['world']);camera.encoder=net.encoder
                block=camera.backbone.encoder.layer[-1];ln=camera.backbone.layernorm;train_pixel=kind=='lastblock'
                pix=list(block.parameters())+list(ln.parameters())
                block.requires_grad_(train_pixel);ln.requires_grad_(train_pixel)
                groups=[dict(params=net.parameters(),lr=.00012)]
                if train_pixel:groups.append(dict(params=pix,lr=.000003))
                opt=torch.optim.AdamW(groups,weight_decay=.002);grads=[];seen=set();hist=[];t0=time.monotonic()
                for k in range(1,steps+1):
                    h,x,a,ep=bank.batch('train',rng,4,norm);seen.update(ep)
                    pred,turn,anchor,_,_=forward(camera,net,h,x,a)
                    loss=pred+weight*turn+anchor
                    if not torch.isfinite(loss):raise ValueError((key,k))
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if train_pixel and (k==1 or k%100==0):grads.append(float(next(block.parameters()).grad.norm()))
                    torch.nn.utils.clip_grad_norm_(list(net.parameters())+(pix if train_pixel else []),2.);opt.step()
                    if k in (1,250,750,steps):
                        val=assess(bank,camera,net,'validation',norm,20);hist.append(dict(step=k,metrics=val))
                        print(key,k,'seconds',round(time.monotonic()-t0),'source demos',len(seen),'validation',np.round(val,4).tolist(),flush=True)
                tmp=path.with_suffix('.part');torch.save(dict(adapt=train_pixel,large=False,encoder=net.encoder.state_dict(),world=net.state_dict(),block=block.state_dict() if train_pixel else {},layernorm=ln.state_dict() if train_pixel else {},action_norm=ck['action_norm'],seed=seed,initial=sha(warm),source=sha(lock)),tmp);tmp.replace(path)
                atomic(receipt,dict(sha256=sha(path),steps=steps,seed=seed,source_demos=len(seen),seconds=time.monotonic()-t0,source_ids=sorted(int(i) for i in seen),validation=hist,visual_gradient=grads,trained_pixel_parameters=sum(p.numel() for p in pix) if train_pixel else 0))
                del opt,camera,net,block,ln,groups,pix;torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('store',type=Path);p.add_argument('--steps',default=1500,type=int);p.add_argument('--seeds',nargs='+',default=[11,22,33],type=int);p.add_argument('--modes',nargs='+',choices=['frozen','lastblock'],default=['lastblock','frozen']);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.store,a.steps,a.seeds,a.modes)

