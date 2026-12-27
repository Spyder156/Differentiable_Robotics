"""Blind physical event classification, short-horizon image-goal planning, and mug identity."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from straight_model import World
from transport import TransportWorld
from pixel_camera import PixelCamera
from train import sha,atomic


def smooth(x):
    z=[x[0]]
    for e in x[1:]:z.append(.25*e+.75*z[-1])
    return torch.stack(z)


class Reader:
    def __init__(self,root,checkpoint):
        self.pixel=None;self.source='raw'
        ck=torch.load(checkpoint,map_location='cuda',weights_only=True)
        if 'transport' in ck:self.net=TransportWorld(ck['transport'])
        else:self.net=World(ck['large'])
        if 'fixed' in ck:
            self.source=ck['fixed'];self.net.encoder=torch.nn.Identity()
        self.net.cuda().eval();self.net.load_state_dict(ck['world'])
        if 'adapt' in ck:
            self.pixel=PixelCamera(root/'dino',root/'data/projections.npz').cuda().load_continuation(checkpoint)
        self.mean,self.sd=ck['action_norm']

    def load(self,path,mug=False):
        with np.load(path) as f:
            if self.pixel is None:
                x=torch.as_tensor(f['inertia' if self.source=='inertia' else 'raw'],device='cuda').float()
            else:
                hf=Path('/tmp/dec28_physical')/(path.parent.name+'_'+path.name)
                h=torch.from_numpy(np.load(hf,mmap_mode='r').copy()).cuda()
                x=torch.cat([self.pixel.cells(b) for b in h.split(12)])
            if mug:
                # For EMA these five observations are not contiguous. Use it only when a full
                # framewise EMA was separately saved; semantics of other arms are unaffected.
                if self.source=='ema' and 'ema_dense' in f:x=torch.tensor(f['ema_dense'],device='cuda').float()
                elif self.source=='ema':return None
                return self.net.encoder(x)
            post=x[13:].reshape(7,8,17,-1)
            seq=torch.cat([x[:13][None].expand(7,-1,-1,-1),post],1)
            if self.source=='ema':seq=torch.stack([smooth(v) for v in seq])
            return self.net.encoder(seq)

    def plan(self,z):
        act=torch.tensor([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1],[.06,0,0,0,0,0,-1]],device='cuda')
        u=((act-self.mean)/self.sd)[:,None,:].expand(-1,4,-1).reshape(3,28)
        u=torch.cat([u,u.new_ones((3,1))],1);hist=z[0,[0,4,8,12]]
        hidden=None;state=None
        for t in range(5):
            state,hidden=self.net.advance(hist[t][None].expand(3,-1,-1) if t<4 else state,u if t>=3 else u[:1].expand(3,-1),hidden)
        goals=z[:3,-1]
        d=(state[:,None]-goals[None]).square().mean((2,3))
        return dict(cost=d.cpu().tolist(),choices=d.argmin(0).cpu().tolist(),shuffled=d.roll(1,0).argmin(0).cpu().tolist())


def event(cal):
    tr=np.concatenate([r['vector'] for r in cal]);labels=np.tile([0,1,2,0,0,0,0],len(cal));weight=np.where(labels==0,.2,1.);weight/=weight.mean()
    mu=np.average(tr,weights=weight,axis=0);x=(tr-mu)*np.sqrt(weight[:,None]);y=(np.eye(3)[labels]-1/3)*np.sqrt(weight[:,None])
    s=np.square(x).sum(1).mean().clip(1e-12,None)
    w=x.T@np.linalg.solve(x@x.T/s+.1*np.eye(len(x)),y)/s
    return mu,w


def physical_rows(reader,files):
    result=[]
    for p in files:
        z=reader.load(p);zflat=z.flatten(2);event_dist=(zflat[1:3,[13,15,20]]-zflat[0,[13,15,20]]).norm(dim=-1)
        shift=(zflat[3:,[13,15,20]]-zflat[:1,[13,15,20]]).norm(dim=-1);med=shift.cpu().numpy()
        with np.load(p) as f:
            states=np.stack([f[key+'_q'][-1] for key in ['hold','close','translate']]);jaw=1000*(states[:,6]-states[:,7]);eef=1000*states[:,:3]
        plan=reader.plan(z)
        result.append(dict(name=p.stem,task='_'.join(p.stem.split('_')[1:3]),vector=(zflat[:,-1]-zflat[:,12]).cpu().numpy().astype('float64'),
            ratio=(event_dist.cpu().numpy()/np.median(med,axis=0).clip(.00000001)).tolist(),native_jaw_mm=jaw.tolist(),eef_xyz_mm=eef.tolist(),plan=plan))
    return result


def physical_summary(rows):
    summary=[]
    for r in rows:
        targets=np.array([0,1,2,0,0,0,0]);p=np.asarray(r['class_pred'])
        rec=[(p[targets==i]==i).mean() for i in (0,1,2)]
        choices=np.asarray(r['plan']['choices']);goals=np.arange(3);jaw=np.asarray(r['native_jaw_mm']);eef=np.asarray(r['eef_xyz_mm'])
        summary.append(rec+[np.mean(rec),np.mean(choices==goals),np.mean(np.asarray(r['plan']['shuffled'])==goals),np.mean(abs(jaw[choices]-jaw)),np.linalg.norm(eef[choices]-eef,axis=1).mean(),*np.asarray(r['ratio'])[:,-1].tolist()])
    tasks=np.asarray([r['task'] for r in rows]);u=np.unique(tasks);arr=np.asarray(summary)
    taskmeans=np.stack([arr[tasks==t].mean(0) for t in u]);rng=np.random.default_rng(231122);boot=taskmeans[rng.integers(0,len(u),size=(10000,len(u)))].mean(1)
    return dict(columns=['stationary recall','jaw recall','arm recall','balanced event accuracy','goal choice accuracy','shuffled action choice accuracy','achieved jaw goal error mm','achieved EE goal error mm','jaw/shift L2 tick8','arm/shift L2 tick8'],tasks=u.tolist(),task_means=taskmeans.tolist(),macro=taskmeans.mean(0).tolist(),ci=np.percentile(boot,[2.5,97.5],axis=0).tolist())


def mug_arrays(reader,folder):
    xx=[];yy=[];groups=[];cond=[]
    for p in sorted(folder.glob('*.npz')):
        z=reader.load(p,mug=True)
        if z is None:return None
        xx.append(torch.cat([z[-1].flatten(),(z[-1]-z[-2]).flatten(),(z[-1]-z[0]).flatten()]).cpu().numpy())
        with np.load(p) as f:yy.append(int(f['labels']));groups.append(int(f['group']));cond.append(str(f['condition']))
    return np.asarray(xx,dtype=np.float64),np.asarray(yy),np.asarray(groups),cond


def run(root,name,checkpoint):
    directory=root/'assay';directory.mkdir(exist_ok=True);out=directory/(name+'.json');lock=directory/(name+'_freeze.json')
    if out.exists():return
    reader=Reader(root,checkpoint);cache=root/'assay_cache';spec=dict(source=sha(checkpoint),past='Full 13-frame history. Dynamics receives equally spaced frames at 0,4,8,12 and the measured intervening hold commands. Full 8-tick candidate plans are represented in two stride-four steps. Candidate matching L2 on whole terminal image representation.',
        classifier='Scene-centered balanced ridge 0.1 fitted to the independent original 16 physical calibration scenes; measured delta from the shared pre-fork frame. No task/state labels as input. Four true image shifts have the stationary class.',
        mug='Separate camera-only linear readout of which mug the scripted continuation delivers. Input endpoint image and two past visual differences. Source includes only successful white/red placements. Score held-out identity conditional on actual delivery and disclose every empty trial. Readout cannot recognize third class unseen at source.')
    with torch.inference_mode():
        cal=physical_rows(reader,sorted((cache/'calibration').glob('*.npz')))
        assert len(cal)==16;mu,w=event(cal)
        classes=np.array([0,1,2,0,0,0,0]);mug=mug_arrays(reader,cache/'mug_train');m=[];weight=None
        if mug is not None:
            mx,my,_,_=mug;vx,vy,_,_=mug_arrays(reader,cache/'mug_validation')
            center=mx.mean(0);xt=mx-center;trace=np.sum(xt**2,1).mean().clip(.000001);alphas=[.001,.01,.1,1.]
            for a in alphas:
                ww=xt.T@np.linalg.solve(xt@xt.T/trace+a*np.eye(len(xt)),np.where(my==1,-1.,1.))/trace
                pred=np.where((vx-center)@ww>0,2,1);m.append((float((pred==vy).mean()),ww))
            idx=int(np.argmax([x[0] for x in m]));weight=m[idx][1];spec['mug_regularizer']=alphas[idx];spec['mug_validation']=[x[0] for x in m]
        atomic(lock,spec)
        rows=physical_rows(reader,sorted((cache/'fresh').glob('*.npz')));assert len(rows)==16
        for r in rows:r['class_pred']=((r.pop('vector')-mu)@w).argmax(1).tolist()
        result=dict(freeze=sha(lock),physical=physical_summary(rows),scenes=rows)
        if weight is not None:
            tx,ty,group,condition=mug_arrays(reader,cache/'mug_test');pred=np.where((tx-center)@weight>0,2,1);valid=ty>0
            ug=np.unique(group);gm=np.array([(pred[(group==g)&valid]==ty[(group==g)&valid]).mean() for g in ug]);rng=np.random.default_rng(35281)
            result['mug']=dict(n=int(len(ty)),eligible=int(valid.sum()),empty=int((~valid).sum()),conditional_accuracy=float((pred[valid]==ty[valid]).mean()),empty_recall=0,unconditional_accuracy=float((pred==ty).mean()),classes=['empty','white','red'],groups=ug.tolist(),group_means=gm.tolist(),interval=np.percentile(rng.choice(gm,(10000,len(gm))).mean(1),[2.5,97.5]).tolist(),pred=pred.tolist(),truth=ty.tolist(),condition=condition)
        atomic(out,result);print(name,result['physical']['macro'],result.get('mug',{}).get('conditional_accuracy'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('name');p.add_argument('checkpoint',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root,a.name,a.checkpoint)

