from pathlib import Path
import io,json,sys,tarfile
import numpy as np
import torch
from actor import row_pca
from whole_token import TOKEN,Encoder,descriptor
from protocol import save,sha

def run(root,pack):
    torch.set_num_threads(3);torch.set_num_interop_threads(1);pa=root.parent
    spec=json.loads((pa/'protocol.json').read_text());ids={r['key']:r for r in spec['cases'] if r['split'] in ('train','validation')};assert set(ids)==set(pack)
    rows=[]
    with np.load(pa/'camera.npz')as w:
        for k in sorted(ids):
            with np.load(io.BytesIO(pack[k]))as b:
                z=row_pca(b['raw'].astype('f'),w);z[1,-1]=z[0,-1];a=b['a']
                for j in (0,1):
                    c=np.vstack([np.zeros(3,'f'),np.cumsum(a[j,:-1,:3],axis=0)])
                    y=(np.column_stack([a[j,:,:3],c,a[j,:,6]])-w['ymean'])/w['yscale']
                    rows.append((ids[k]['split'],z[j],y.flatten()))
    train=np.array([r[0]=='train'for r in rows]);Y=np.stack([r[2]for r in rows]);center=Y[train].mean(0);_,sing,B=np.linalg.svd((Y[train]-center).astype('d'),full_matrices=False);B=B[:TOKEN].astype('f')
    scale=np.maximum((sing[:TOKEN]/np.sqrt(train.sum())).astype('f'),.18);f=dict(plan_center=center,plan_basis=B,token_scale=scale)
    target=((Y-center)@B.T)/scale;weights={};base=torch.from_numpy(center);basis=torch.from_numpy(B);amp=torch.from_numpy(scale);all_y=torch.from_numpy(Y)
    for kind in ('direct','geometry','static'):
        X=np.stack([descriptor(r[1],kind)for r in rows]);mean=X[train].mean(0);std=np.maximum(X[train].std(0),.08).astype('f');f[kind+'_mean']=mean;f[kind+'_scale']=std
        X=torch.from_numpy(np.clip((X-mean)/std,-8,8));trainix=np.where(train)[0];vx=np.where(~train)[0];zt=torch.from_numpy(target)
        torch.manual_seed(296405);net=Encoder();opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.015);gen=torch.Generator().manual_seed(19412);best=None;curve=[]
        for ep in range(200):
            net.train()
            for ix in torch.randperm(len(trainix),generator=gen).split(24):
                ix=trainix[ix.numpy()];v=net(X[ix]);decoded=(v*amp)@basis+base
                loss=torch.nn.functional.smooth_l1_loss(decoded,all_y[ix])+.02*torch.nn.functional.smooth_l1_loss(v,zt[ix])
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            net.eval()
            with torch.no_grad():v=net(X[vx]);pred=(v*amp)@basis+base;val=float(torch.nn.functional.smooth_l1_loss(pred,all_y[vx]))
            curve.append(val)
            if best is None or val<best[0]:
                best=(val,ep);torch.save(net.state_dict(),root/(kind+'.pt'))
        weights[kind]=dict(best=best,source_validation_curve=curve,learned_encoder_parameters=sum(x.numel()for x in net.parameters()))
    np.savez_compressed(root/'codec.npz',**f)
    reconstructed=(target*scale)@B+center;err=np.mean(np.square(reconstructed-Y),axis=1)
    save(root/'fit.json',dict(parent_fit=sha(pa/'fit.json'),protocol=sha(root/'protocol.json'),source_physical_paths=int(train.sum()),source_observed_ticks=int(train.sum())*64,validation_paths=int((~train).sum()),token_dimensions=TOKEN,
        source_action_code_variance_retained=float(np.square(sing[:TOKEN]).sum()/np.square(sing).sum()),source_validation_privileged_codec_mse=float(err[~train].mean()),source_variance_top8=float(np.square(sing[:8]).sum()/np.square(sing).sum()),decoding='One common source command-space PCA codec of completed source motor trajectories. The token encoder is trained through its fixed decoder using every source action tick, with a small auxiliary code loss. At execution the decoder takes a 96D code and phase as its only goal-specific information.',models=weights,files={k:sha(root/k)for k in ['codec.npz','direct.pt','static.pt','geometry.pt']}))
if __name__=='__main__':
    root=Path(sys.argv[1]);data={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*')as t:
        for m in t:
            if m.isfile() and m.name.endswith('.npz'):data[Path(m.name).stem]=t.extractfile(m).read()
    run(root,data)
