"""Score fixed cameras on paired ordered demonstrations, optical shifts and an independent visual probe."""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from camera import Tail, load_camera, write, sha
from study import Data, Motor, distance, metrics

def ap(y,score):
    y=np.asarray(y,dtype=np.int32);score=np.asarray(score)
    if not y.sum():return None
    order=np.argsort(-score,kind='stable');y=y[order];score=score[order]
    end=np.r_[np.flatnonzero(score[:-1]!=score[1:]),len(y)-1]
    tp=y.cumsum()[end];return float((np.diff(np.r_[0,tp])*(tp/(end+1))).sum()/tp[-1])

def directional_ap(classes,score,pad=0):
    ys=[];ss=[]
    for d in (1,2):
        y=classes==d
        if pad:
            ctx=np.pad(y,((0,0),(pad,pad)))
            y=np.logical_or.reduce([ctx[:,i:i+y.shape[1]] for i in range(2*pad+1)])
        ys.append(y.ravel());ss.append(score[...,d-1].ravel())
    return ap(np.concatenate(ys),np.concatenate(ss))

def spectrum(z,original):
    z=z.float();z=z-z.mean(0);gram=z@z.T/z.shape[1]
    ev=torch.linalg.eigvalsh(gram.double()).clamp_min(0);p=ev/ev.sum().clamp_min(1e-12)
    original=original-original.mean(0);teacher=original@original.T/original.shape[1]
    return dict(entropy_rank=float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum())),
                participation=float(1/p.square().sum()),top3_share=float(p[-3:].sum()),variance=float(gram.diag().mean()),
                centered_cka=float((teacher*gram).sum()/(teacher.norm()*gram.norm()).clamp_min(1e-12)),observations=len(z))

def probe_x(v,projection):
    z=v@projection
    return torch.cat([z[:,:,4:],z[:,:,4:]-z[:,:,3:-1]],-1)

def fit_probe(features,targets):
    x=features.flatten(0,1).float();y=targets.flatten(0,1).float()
    mu=x.mean(0);sd=x.std(0).clamp_min(.0001);X=(x-mu)/sd;ym=y.mean(0)
    scale=.03*len(X)
    return dict(mu=mu,sd=sd,ym=ym,b=torch.linalg.solve(X.T@X+scale*torch.eye(X.shape[1],device=X.device),X.T@(y-ym)))

def sensor_stats(v,ds,ii):
    optical=distance(v[:,1]-v[:,0]).clamp_min(0).sqrt()
    inc=v[:,0,1:]-v[:,0,:-1];step=distance(inc).clamp_min(0).sqrt()
    angle=F.cosine_similarity(inc[:,1:],inc[:,:-1],dim=-1,eps=1e-8).clamp(-1,1).acos().rad2deg()
    events=ds.ev[ii]!=0
    return torch.stack([optical.mean(1),step.mean(1),(step[:,3:]*events).sum(1),events.sum(1),
                        (step[:,3:]*(~events)).sum(1),(~events).sum(1),angle.mean(1)],1).cpu().numpy()

@torch.inference_mode()
def score(root,ds,tag,label,cksum,thr,proj,fit_independent):
    folder=root/'evaluation';folder.mkdir(exist_ok=True)
    name=f'{tag}_{label}';dest=folder/(name+'.json')
    if dest.is_file():return
    ckpath=root/'models'/(tag+('.pt' if label=='fixed' else '.best.pt'))
    assert sha(ckpath)==cksum
    data=torch.load(ckpath,weights_only=True,map_location='cuda')
    net=Motor().cuda().eval();net.load_state_dict(data['motor'])
    tail=None
    if data['camera'] is not None:
        tail=Tail(load_camera(root));tail.load_state_dict(data['camera']);tail.eval()
    out={};probe=None
    splits=['train','validation','familiar','withheld'] if fit_independent else ['validation','familiar','withheld']
    for split in splits:
        ids=ds.ids[split];records=[];vision=[];motions=[];anch=[];anchmotions=[];sens=[];px=[];targets=[]
        for offset in range(0,len(ids),4):
            ii=ids[offset:offset+4];v=ds.visual(ii,tail);x=probe_x(v,proj)
            norm=(ds.action[ii,:,:6]-ds.amu)/ds.asd
            if split=='train':
                px.append(x[:,0]);targets.append(torch.cat([norm,ds.sg[ii,:,None].float(),F.one_hot(ds.ev[ii],3)[:,:,1:].float()],-1))
                continue
            anchor=ds.visual(ii,None);sel=[4,10,16,22];earlier=[i-1 for i in sel]
            vision.append(v[:,0,sel].reshape(-1,2304));motions.append((v[:,0,sel]-v[:,0,earlier]).reshape(-1,2304))
            anch.append(anchor[:,0,sel].reshape(-1,2304));anchmotions.append((anchor[:,0,sel]-anchor[:,0,earlier]).reshape(-1,2304))
            sens.append(sensor_stats(v,ds,ii));arm,grip,ev=ds.motor(ii,net,v)
            err=(arm[:,:,4:]-norm[:,None]).abs().mean((2,3)).cpu().numpy();g=((grip[:,:,4:]>=0)==ds.sg[ii,None]).float().mean(2).cpu().numpy();pr=ev.softmax(-1).cpu().numpy()
            if probe:
                est=((x-probe['mu'])/probe['sd'])@probe['b']+probe['ym']
                ridge_err=(est[...,:6]-norm[:,None]).abs().mean((2,3)).cpu().numpy()
                ridge_grip=((est[...,6]>=.5)==ds.sg[ii,None]).float().mean(2).cpu().numpy()
                ridge_scores=est[...,7:].cpu().numpy()
            for j,i in enumerate(ii):
                rec=dict(**ds.plan[i],index=int(i),errors=err[j],grip=g[j],probs=pr[j],event=ds.ev[i].cpu().numpy())
                if probe:rec.update(ridge_err=ridge_err[j],ridge_grip=ridge_grip[j],ridge_scores=ridge_scores[j])
                records.append(rec)
        if split=='train':
            probe=fit_probe(torch.cat(px),torch.cat(targets));torch.save({k:v.cpu() for k,v in probe.items()},folder/(name+'_vision_ridge.pt'));continue
        sensory=np.concatenate(sens);modes={}
        probs=np.stack([r['probs'] for r in records]);events=np.stack([r['event'] for r in records]);taskids=np.array([r['task'] for r in records])
        raw=dict(ids=ids,task=taskids,events=events,probs=probs.astype(np.float16),errors=np.array([r['errors'] for r in records]),
                 grip_accuracy=np.array([r['grip'] for r in records]),sensory=sensory)
        if probe:raw.update(ridge_scores=np.array([r['ridge_scores'] for r in records],dtype=np.float16),ridge_errors=np.array([r['ridge_err'] for r in records]),ridge_grip=np.array([r['ridge_grip'] for r in records]))
        np.savez_compressed(folder/(name+'_'+split+'.npz'),**raw)
        for vi,k in enumerate(('clean','jitter')):
            ms=metrics(records,thr,vi);ms.pop('window')
            for t,stats in ms['task'].items():
                mask=taskids==int(t);o=sensory[mask]
                stats.update(optical=float(o[:,0].mean()),physical=float(o[:,1].mean()),phys_optical=float(o[:,1].mean()/o[:,0].mean()),
                             event_physical=float(o[:,2].sum()/o[:,3].sum()) if o[:,3].sum() else None,
                             ordinary_physical=float(o[:,4].sum()/o[:,5].sum()),turn=float(o[:,6].mean()))
                stats['event_AP']=directional_ap(events[mask],probs[mask,vi,4:,1:])
                stats['near_AP']=directional_ap(events[mask],probs[mask,vi,4:,1:],2)
                if probe:
                    stats['vision_MAE']=float(raw['ridge_errors'][mask,vi].mean());stats['vision_grip']=float(raw['ridge_grip'][mask,vi].mean())
                    stats['vision_AP']=directional_ap(events[mask],raw['ridge_scores'][mask,vi].astype(np.float32))
            for key in next(iter(ms['task'].values())):
                if key in ('tp','alerts','events'):continue
                arr=[x[key] for x in ms['task'].values() if x[key] is not None]
                ms['macro'][key]=float(np.mean(arr)) if arr else None
            modes[k]=ms
        out[split]=dict(motor=modes,state=spectrum(torch.cat(vision),torch.cat(anch)),velocity=spectrum(torch.cat(motions),torch.cat(anchmotions)),
                        episodes=len({ds.plan[int(i)]['ep'] for i in ids}),windows=len(ids),events=int((events>0).sum()))
    write(dest,dict(tag=tag,checkpoint=label,checkpoint_sha=cksum,threshold=thr,results=out))
    print(name,{s:round(v['motor']['clean']['macro']['mae'],3) for s,v in out.items()},flush=True)

def main(root,study,with_best=False):
    lock=json.loads((root/(study+'_fit_lock.json')).read_text());assert lock['data']==sha(root/'data_lock.json')
    ds=Data(root);gen=torch.Generator(device='cuda').manual_seed(8854);projection=torch.randn(2304,96,device='cuda',generator=gen)/math.sqrt(2304)
    for tag,arm in lock['arms'].items():
        score(root,ds,tag,'fixed',arm['fixed_sha'],arm['threshold'],projection,True)
    if with_best:
        for tag,arm in lock['arms'].items():
            if arm['chosen']<450:score(root,ds,tag,'selected',arm['selected_sha'],arm['best_threshold'],projection,False)
    print('Evaluation complete',study,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('study');p.add_argument('--best',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);main(a.root,a.study,a.best)
