"""Fit identical deterministic camera predictors separately on repeated versus mixed physical actions."""
from pathlib import Path
import json,sys
import numpy as np
from switch_control import direct_features,transition_features
from protocol import sha,save

def collect(records,frame,center,scale,mode):
    k=('repeat','mixed').index(mode);wx=[];wy=[];dx=[];dy=[];action_ids=[];f0=[]
    for record in records:
        z=(record['raw'][k]@frame-center)/scale
        first=np.arange(7);sec=record['commands'][k,:,1]
        start,mid,end=z[:,0],z[:,1],z[:,2];vl=mid-start
        zero=np.zeros_like(start)
        wx.extend([transition_features(start,zero,-1,first),transition_features(mid,vl,first,sec)])
        wy.extend([vl,end-mid]);action_ids.extend([first,sec]);f0.append(vl)
        dx.extend([direct_features(start,vl,zero,-1,1),direct_features(mid,end-mid,vl,first,1),direct_features(start,end-start,zero,-1,2)])
        dy.extend([first,sec,first])
    return np.concatenate(wx),np.concatenate(wy),np.concatenate(action_ids),np.concatenate(dx),np.concatenate(dy),np.stack(f0).mean(0)


def ridge(x,y,lamb):
    x=x.astype('d');target=y.astype('d');xt=x.T
    return np.linalg.solve(xt@x+lamb*np.eye(x.shape[1]),xt@target).astype('f')


def run(root):
    protocol=json.loads((root/'protocol.json').read_text());sets={}
    for k in ('train','validation'):
        sets[k]=[]
        for row in protocol['source']:
            if row['split']==k:
                with np.load(root/'calibration'/(row['key']+'.npz')) as f:
                    assert np.array_equal(f['q'][0,:,:4],f['q'][1,:,:4])
                    assert np.array_equal(f['raw'][0,:,:2],f['raw'][1,:,:2])
                    sets[k].append(dict(raw=f['raw'],commands=f['commands']))
    with np.load(root.parent/'forward.npz') as f:frame=f['raw_metric_w']
    source=np.stack([r['raw'][0,0,0]@frame for r in sets['train']]);center=source.mean(0)
    # Single global scale preserves the original relative coordinate weights of the motor-calibrated frame.
    scale=float(np.sqrt(np.square(np.stack([r['raw'][0,:,1]@frame-r['raw'][0,:,0]@frame for r in sets['train']])).sum(-1).mean()))
    data={(s,k):collect(rs,frame,center,scale,k)for s,rs in sets.items()for k in ('repeat','mixed')}
    penalties=[.3,3.,30.];grid={};weights={};modes=('repeat','mixed')
    for penalty in penalties:
        term={}
        for k in modes:
            x,y,actions,dx,dy,base=data[('train',k)]
            world=ridge(x,y-base[actions],penalty);direct=ridge(dx,np.eye(7)[dy],penalty)
            weights[(penalty,k)]=(base,world,direct)
            term[k]={}
            for vk in modes:
                vx,vy,va,vdx,vdy,_=data[('validation',vk)]
                diff=base[va]+vx@world-vy
                one=base[va]+vx@world
                term[k][vk]=dict(world_mse=float(np.square(diff).mean()),direct_accuracy=float(((vdx@direct).argmax(1)==vdy).mean()),count=len(vy),second_stage_mse=float(np.square(diff.reshape(-1,2,7,7)[:,1]).mean()))
        grid[penalty]=term
    loss=lambda lam,k:np.mean([grid[lam][m][v][k]for m in modes for v in modes])
    lworld=min(penalties,key=lambda l:loss(l,'world_mse'));ldirect=max(penalties,key=lambda l:loss(l,'direct_accuracy'))
    out=dict(frame=frame,center=center,scale=np.array(scale,'f'))
    for k in modes:
        base,world,_=weights[(lworld,k)];direct=weights[(ldirect,k)][2]
        out.update({k+'_baseline':base,k+'_world':world,k+'_direct':direct})
    np.savez(root/'weights.npz',**out)
    save(root/'fit.json',dict(protocol=sha(root/'protocol.json'),weights=sha(root/'weights.npz'),calibration={r['key']:sha(root/'calibration'/(r['key']+'.npz'))for r in protocol['source']},fit=sha(Path(__file__)),ridge_world=lworld,ridge_direct=ldirect,grid=grid,
         train_histories=len(sets['train']),val_histories=len(sets['validation']),per_arm_train_physical_paths=7*len(sets['train']),per_arm_val_physical_paths=7*len(sets['validation']),world_parameters=out['repeat_world'].size+out['repeat_baseline'].size,direct_parameters=out['repeat_direct'].size))


if __name__=='__main__':run(Path(sys.argv[1]))
