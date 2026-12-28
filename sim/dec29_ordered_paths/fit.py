"""Action-supervised every-tick training from streamed, physically measured source paths."""
import io,json,sys,tarfile
from pathlib import Path
import numpy as np
import torch
from actor import context,local,fixed_ref,RouteHead,row_pca,linear,normq,staticq
from protocol import sha,save


def ridge(x,y,reg):
    x=np.column_stack([x,np.ones(len(x),'f')]).astype('d');y=y.astype('d');return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@y).astype('f')

def norm(x,floor):
    m=x.mean(0);std=x.std(0);return m.astype('f'),np.maximum(std,floor).astype('f')

def fit(root,records):
    torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.manual_seed(296121);rng=np.random.default_rng(296121);spec=json.loads((root/'protocol.json').read_text())
    groups={r['key']:r for r in spec['cases'] if r['split'] in ('train','validation')};assert set(records)==set(groups)
    train=[v for k,v in records.items() if groups[k]['split']=='train'];x=np.concatenate([r['raw'].reshape(-1,1260).astype('f')for r in train])
    scale=np.sqrt(np.mean(x*x,axis=0));scale=np.maximum(scale,np.tile(np.maximum(np.quantile(scale.reshape(-1,7),.5,axis=0)*.30,.00002),180)).astype('f')
    X=np.clip(x/scale,-12,12);w0,v=np.linalg.eigh(X.T@X/len(X));basis=v[:,-64:][:,::-1].copy();sc=(1/np.sqrt(np.maximum(w0[-64:][::-1],.02*np.max(w0)))).astype('f')
    # Preserve exact inference coordinates: unclipped PCA and clipped learned visual action-integral decoder.
    w=dict(raw_scale=scale,pca=basis,pca_scale=sc)
    def useful(r):
        a=r['a'];Q=r['q'];c=np.concatenate([np.zeros((2,1,3),'f'),np.cumsum(a[:,:,:3],axis=1)],axis=1)
        prev=np.concatenate([np.zeros((2,1,3),'f'),a[:,:,:3]],axis=1)
        jaw=np.concatenate([a[:,:1,6],a[:,:,6]],axis=1)
        return c,prev,jaw
    Y=[];P=[]
    for r in train:
        c,prev,jaw=useful(r);Y.append(np.concatenate([c,jaw[:,:,None]],axis=-1).reshape(-1,4));q=r['q']
        for j in (0,1):
            s=normq(q[j],q[j,0]);P.append(np.column_stack([s,s*staticq(q[j,0]),np.broadcast_to(staticq(q[j,0]),(65,8)),prev[j]]))
    Y=np.concatenate(Y);w['vis_coef']=ridge(X,Y,200.);w['body_coef']=ridge(np.concatenate(P),Y,2.);del X,x
    cache={}
    for k,r in records.items():
        z=row_pca(r['raw'].astype('f'),w);v=linear(np.clip(r['raw'].astype('f').reshape(-1,1260)/scale,-12,12),w['vis_coef']).reshape(2,65,4)
        # Exact same final prompt image, including in source fitting; first observed camera is already identical.
        z[1,-1]=z[0,-1];v[1,-1]=v[0,-1];c,_,_=useful(r)
        y=np.concatenate([r['a'][:,:,:3],c[:,:-1],r['a'][:,:,6:7]],axis=-1)
        cache[k]=dict(z=z,v=v,y=y,home=r['q'][0,0])
    train_y=np.concatenate([v['y'].reshape(-1,7)for k,v in cache.items() if groups[k]['split']=='train']);w['ymean'],w['yscale']=norm(train_y,.04)
    results={}
    for mode in ('fixed','direct','geometry'):
        a={s:[[],[],[]]for s in ('train','validation')}
        for k,r in cache.items():
            for j in (0,1):
                z,v=r['z'][j],r['v'][j]
                if mode=='fixed':z=fixed_ref(z);v=fixed_ref(v)
                g=context(z,mode);l=local(z,v,r['home']);dst=a[groups[k]['split']]
                dst[0].append(g);dst[1].append(l);dst[2].append(r['y'][j])
        a={s:[np.concatenate(t)for t in d]for s,d in a.items()}
        tr=a['train'];w[mode+'_gm'],w[mode+'_gs']=norm(tr[0],.075);w[mode+'_lm'],w[mode+'_ls']=norm(tr[1],.10)
        for s,(g,h,y)in list(a.items()):
            a[s]=[torch.from_numpy(np.clip((g-w[mode+'_gm'])/w[mode+'_gs'],-8,8)),torch.from_numpy(np.clip((h-w[mode+'_lm'])/w[mode+'_ls'],-8,8)),torch.from_numpy((y-w['ymean'])/w['yscale'])]
        torch.manual_seed(296121);model=RouteHead(a['train'][1].shape[1]);optim=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.012);best=None;log=[]
        gg,hh,yy=a['train'];gen=torch.Generator().manual_seed(191)
        for ep in range(32):
            model.train()
            for ix in torch.randperm(len(yy),generator=gen).split(192):
                gy=gg[ix];hy=hh[ix];pr=model(gy,hy);loss=torch.nn.functional.smooth_l1_loss(pr,yy[ix])
                optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);optim.step()
            model.eval()
            with torch.inference_mode():
                gv,hv,yv=a['validation'];pred=model(gv,hv);score=float(torch.nn.functional.smooth_l1_loss(pred,yv))
            log.append(score)
            if best is None or score<best[0]:
                best=(score,ep);torch.save(dict(model=model.state_dict(),n_local=hh.shape[1]),root/(mode+'.pt'))
        results[mode]=dict(source_validation_best=best,validation_history=log,train_ticks=len(yy),validation_ticks=len(yv),fitted_parameters=sum(z.numel()for z in model.parameters()))
    np.savez_compressed(root/'camera.npz',**w)
    save(root/'fit.json',dict(models=results,files={k:sha(root/k)for k in ['camera.npz','geometry.pt','direct.pt','fixed.pt']},source_protocol=sha(root/'protocol.json'),interventions=sha(root/'interventions.json'),visible_dimensions=1260,learned_coordinate_dimension=64,signed_plane_count=2016,training_physical_paths=120,validation_physical_paths=30))

if __name__=='__main__':
    r=Path(sys.argv[1]);pack={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*')as tar:
        for f in tar:
            if f.isfile() and f.name.endswith('.npz'):
                with np.load(io.BytesIO(tar.extractfile(f).read()))as z:pack[Path(f.name).stem]={k:z[k].astype('f')for k in z.files}
    fit(r,pack)
