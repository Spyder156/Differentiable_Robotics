"""Source-only calibration; all data choices are fixed before the first native goal-control run."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from torch.nn import functional as F

from control import Forward,InverseNet,inverse_vectors
from protocol import sha,save


def direct_arrays(start,end):
    centers=np.broadcast_to(start[:,None],end[:,:,0].shape);mid=end[:,:,0];finish=end[:,:,1]
    flat=lambda x:x.reshape(-1,x.shape[-1]);k=len(start)*7
    return np.vstack([flat(centers),flat(centers),flat(mid)]),np.vstack([flat(mid-centers),flat(finish-centers),flat(finish-mid)]),np.repeat([1,2,1],k),np.tile(np.tile(np.arange(7),len(start)),3)


def fit_inverse(root, enc, train, val):
    sx,dx,duration,y=direct_arrays(*train);vx,vd,vt,vy=direct_arrays(*val)
    stats=[sx.mean(0),1/sx.std(0).clip(.03),1/dx.std(0).clip(.01)]
    x=inverse_vectors(sx,dx,duration,stats);v=inverse_vectors(vx,vd,vt,stats)
    X=np.c_[x,np.ones(len(x),dtype='f')].astype('float64');V=np.c_[v,np.ones(len(v),dtype='f')]
    G=X.T@X;B=X.T@np.eye(7)[y];s=np.trace(G)/len(G)
    candidates=[];records={}
    for a in [.01,.1,1.,10.]:
        coef=np.linalg.solve(G+a*s*np.eye(len(G)),B).astype('f');score=float(((V@coef).argmax(1)==vy).mean())
        records[f'ridge_{a}']=score;candidates.append((score,dict(kind='ridge',coef=torch.from_numpy(coef),alpha=a)))
    x=torch.from_numpy(x);v=torch.from_numpy(v);y=torch.from_numpy(y);torch.manual_seed(7011)
    net=InverseNet(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001);best=-1
    for step in range(540):
        idx=torch.randint(len(x),(96,));loss=F.cross_entropy(net(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
        if step%30==29:
            net.eval()
            with torch.no_grad():score=float((net(v).argmax(1).numpy()==vy).mean())
            net.train()
            if score>best:
                best=score;state={k:t.clone() for k,t in net.state_dict().items()};best_step=step+1
    records['neural']=best;candidates.append((best,dict(kind='neural',state=state,width=x.shape[-1],steps=best_step)))
    quality,ck=max(candidates,key=lambda p:p[0]);ck['stats']=[torch.from_numpy(v) for v in stats]
    torch.save(ck,root/(enc+'_inverse.pt'))
    return dict(all_validation=records,selected=ck['kind'],score=quality,sample_count=len(x))


def run(study, root, upstream):
    sys.path.insert(0,str(upstream))
    from action_frame import camera,encode,frame,load_source,planning,prototypes
    root.mkdir(parents=True,exist_ok=True)
    if (root/'fit.json').exists():raise FileExistsError('Already fitted; existing source lock retained')
    rows=json.loads((study/'counterfactual/protocol.json').read_text())['rows'];pack={};audit={};source={}
    for part,n in [('train',240),('validation',60)]:
        rs=[r for r in rows if r['split']==part];assert len(rs)==n and all(r['suite']!='10' and r['suite']!='90' for r in rs)
        source[part]=load_source(study,rs)
    for name,tag in [('raw','raw'),('straight','guarded_straight')]:
        net=camera(study,tag,11);pairs={k:[encode(net,a).astype('float32') for a in tup] for k,tup in source.items()}
        diffs={k:np.stack([end[:,:,0]-z[:,None],end[:,:,1]-end[:,:,0]],axis=2) for k,(z,end) in pairs.items()}
        tr,va=diffs['train'],diffs['validation'];shrinkages=(.05,.25,1.)
        transforms=[frame(tr,s) for s in shrinkages];quality=[float(planning(va@w,prototypes(tr@w)).mean()) for w in transforms];best=int(np.argmax(quality))
        fits=[(name+'_euclidean',None,tr),(name+'_metric',transforms[best],tr)]
        if name=='raw':
            rng=np.random.default_rng(4187);permuted=np.stack([s[rng.permutation(7)] for s in tr]);fits.append(('raw_shuffled',frame(permuted,shrinkages[best]),permuted))
        audit[name]=dict(shrinkages=shrinkages,validation=quality,selected=shrinkages[best],inverse=fit_inverse(root,name,pairs['train'],pairs['validation']),forward={})
        for arm,w,train in fits:
            t=train if w is None else train@w;v=va if w is None else va@w;mu=t.mean(0)
            penalties=(0.,.03,.15);quals=[]
            for p in penalties:
                forward=Forward(np.zeros(0,dtype='f'),mu,p);correct=[]
                for sample in v:
                    for a,d in enumerate(sample):
                        correct.extend([int(forward.plan(d[0],1)[0]==a),int(forward.plan(d.sum(0),2)[0]==a)])
                quals.append(float(np.mean(correct)))
            ind=int(np.argmax(quals));pack[arm+'_w']=np.zeros(0,dtype='f') if w is None else w
            pack[arm+'_mu']=mu;pack[arm+'_penalty']=np.asarray(penalties[ind]);audit[name]['forward'][arm]=dict(grid=penalties,validation=quals,selected=penalties[ind])
    np.savez(root/'forward.npz',**pack)
    save(root/'fit.json',dict(audit=audit,fit_sha=sha(Path(__file__)),policy_sha=sha(Path(__file__).with_name('control.py')),
                              protocol=sha(root/'protocol.json'),files={p.name:sha(p) for p in [root/'forward.npz',root/'raw_inverse.pt',root/'straight_inverse.pt']},
                              dependency_sha={n:sha(upstream/n) for n in ['action_frame.py','pixel_camera.py','straight_model.py']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('out',type=Path);p.add_argument('upstream',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.study,a.out,a.upstream)
