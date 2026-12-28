"""Causally remove within-window optical changes or delay the image for the exact same trained motor."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from study import Data,Motor,metrics
from camera import Tail,load_camera,sha,write

@torch.inference_mode()
def run(root):
    ds=Data(root);out=root/'use';out.mkdir(exist_ok=True);arms={}
    for p in sorted(root.glob('*_fit_lock.json')):arms.update(json.loads(p.read_text())['arms'])
    for tag,decl in arms.items():
        path=out/(tag+'.json')
        if path.exists():continue
        ck=root/'models'/(tag+'.pt');assert sha(ck)==decl['fixed_sha'];weights=torch.load(ck,map_location='cuda',weights_only=True)
        net=Motor().cuda().eval();net.load_state_dict(weights['motor']);tail=None
        if weights['camera']:
            tail=Tail(load_camera(root)).eval();tail.load_state_dict(weights['camera'])
        results={}
        for part in ('familiar','withheld'):
            ids=ds.ids[part];native_arm=[];actual_arm=[];sets={k:[] for k in ('true','first','mean','finger_mean','delay')}
            for j in range(0,len(ids),4):
                ii=ids[j:j+4];v=ds.visual(ii,tail)[:,:1];q=(ds.q[ii]-ds.qmu)/ds.qsd;y=(ds.action[ii,:,:6]-ds.amu)/ds.asd
                qf=q.clone();qf[...,6:]=0
                modes={'true':(v,q),'first':(v[:,:,:1].expand_as(v),q),'mean':(torch.zeros_like(v),q),'finger_mean':(v,qf),'delay':(torch.cat([v[:,:,:1],v[:,:,:-1]],2),q)}
                for condition,(x,pose) in modes.items():
                    arm,grip,e=net(x,pose,ds.text[ii]);err=(arm[:,:,4:]-y[:,None]).abs().mean((2,3)).cpu().numpy()
                    if condition=='true':
                        native_arm.append((arm[:,0,4:]*ds.asd+ds.amu).cpu().numpy())
                        actual_arm.append(ds.action[ii,:,:6].cpu().numpy())
                    acc=((grip[:,:,4:]>=0)==ds.sg[ii,None]).float().mean(2).cpu().numpy();probs=e.softmax(-1).cpu().numpy()
                    for k,i in enumerate(ii):sets[condition].append(dict(**ds.plan[i],index=int(i),errors=err[k],grip=acc[k],probs=probs[k],event=ds.ev[i].cpu().numpy()))
            results[part]={k:metrics(rows,decl['threshold'],0) for k,rows in sets.items()}
            pred=np.concatenate(native_arm);actual=np.concatenate(actual_arm)
            np.savez_compressed(out/(tag+'_'+part+'_arm.npz'),ids=ids,predicted=pred.astype(np.float16),actual=actual.astype(np.float16),source_mean=ds.amu.cpu().numpy(),source_scale=ds.asd.cpu().numpy())
            amp={}
            for task in sorted({ds.plan[i]['task'] for i in ids}):
                mask=np.array([ds.plan[i]['task']==task for i in ids]);yy=actual[mask].reshape(-1,6);pp=pred[mask].reshape(-1,6);mu=ds.amu.cpu().numpy()
                amp[str(task)]=dict(native_mae=float(np.abs(yy-pp).mean()),source_mean_mae=float(np.abs(yy-mu).mean()),arm_rms=float(np.sqrt(np.mean((pp-mu)**2))),demonstrated_rms=float(np.sqrt(np.mean((yy-mu)**2))),axis_correlation=[float(np.corrcoef(aa,bb)[0,1]) if aa.std()>1e-8 and bb.std()>1e-8 else None for aa,bb in zip(yy.T,pp.T)])
            results[part]['native_scale']=amp
            reference=json.loads((root/'evaluation'/(tag+'_fixed.json')).read_text())['results'][part]['motor']['clean']['macro']
            assert abs(results[part]['true']['macro']['mae']-reference['mae'])<2e-5
        write(path,dict(model=tag,weights=decl['fixed_sha'],protocol=sha(root/'code/USE_PROTOCOL.md'),results=results))
        print('causal ablation',tag,flush=True)
    write(out/'complete.json',dict(program=sha(Path(__file__)),files={k:sha(out/(k+'.json')) for k in arms}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
