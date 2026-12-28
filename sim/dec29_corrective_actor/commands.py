"""Measure current action and jaw agreement separately on untouched validation installments."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from fit import Data
from register import FAMILIES,KINDS,SEEDS,write,sha

@torch.inference_mode()
def evaluate(root,cold,assets):
    sys.path.insert(0,str(cold/'code'));from study import Policy
    ds=Data(root,json.loads((root/'protocol.json').read_text()),assets)
    metrics={};physical_events={}
    for tag in ('expert','validation_mixed'):
        data=ds.materialize(('validation',tag));metrics[tag]={}
        unique=set();total=0;per={}
        for trial,arm,begin in ds.windows['validation',tag]:
            grip=ds.rows[trial,arm][3][begin:begin+24,6].cpu().numpy()>0
            indices=1+np.flatnonzero(grip[1:]!=grip[:-1]);total+=len(indices)
            for i in indices:unique.add((trial,arm,begin+int(i),int(grip[i])))
        for trial,arm,t,closed in sorted(unique):
            per.setdefault(trial,[]).append({'record':arm,'tick':t,'requested_close':bool(closed)})
        physical_events[tag]=dict(overlapping_event_exposures=total,unique_recorded_events=len(unique),by_physical_start=per)
        for seed in SEEDS:
            for kind in KINDS:
                for name in FAMILIES:
                    k=f'{name}_{kind}_{seed}';p=root/'models'/(k+'.pt');ck=torch.load(p,map_location='cuda',weights_only=True)
                    net=Policy({a:ck[a]for a in ('zm','zs','qm','qs','am','ast')},512).cuda().eval();net.load_state_dict(ck);preds=[];targets=[];fresh=[];cut=[]
                    for j in range(0,len(data[0]),16):
                        z,q,prev,lang,a,teacher=[v[j:j+16]for v in data];sc,logit,tok,h=net.observe(z.float(),q,prev,lang);_,ch=net.distribution(sc,logit,kind)
                        pred=net.trajectories(tok,h,ch[:,None])[:,0]*net.ast+net.am
                        preds.append(pred.clamp(-1,1).cpu().numpy());targets.append(a.cpu().numpy());fresh.append(teacher[:,:,0].cpu().numpy());cut.extend(ch.tolist())
                    p=np.concatenate(preds);y=np.concatenate(targets);f=np.concatenate(fresh);z=np.abs(p[:,:,:6]-y[:,:,:6]);pf=p[:,:,6]>=0;g=y[:,:,6]>0
                    changes=np.diff(g.astype('i'),axis=1)!=0;flips=np.zeros_like(g);flips[:,1:]=changes
                    # Match events by direction within each window. A late first request cannot receive repeated credit from overlapping events.
                    timing={}
                    for radius in (0,2,4):
                        tot=hit=predicted=0;lags=[]
                        for truth,guess in zip(g,pf):
                            for sign in (True,False):
                                refs=np.flatnonzero((truth[1:]!=truth[:-1])&(truth[1:]==sign))+1
                                candidates=list(np.flatnonzero((guess[1:]!=guess[:-1])&(guess[1:]==sign))+1)
                                tot+=len(refs);predicted+=len(candidates)
                                for t in refs:
                                    nearest=min(candidates,key=lambda v:abs(v-t),default=None)
                                    if nearest is not None and abs(nearest-t)<=radius:
                                        hit+=1;lags.append(int(nearest-t));candidates.remove(nearest)
                        timing[str(radius)]=dict(reference=tot,predicted=predicted,matched=int(hit),recall=hit/tot if tot else None,precision=hit/predicted if predicted else None,mean_lag=float(np.mean(lags))if lags else None)
                    metrics[tag][k]=dict(event_timing=timing,windows=len(p),ticks=int(g.size),xyz_native_mae=float(z[:,:,:3].mean()),wrist_native_mae=float(z[:,:,3:].mean()),signed_gripper_accuracy=float((pf==g).mean()),close_ticks=int(g.sum()),open_ticks=int((~g).sum()),correct_close=int((pf&g).sum()),correct_open=int(((~pf)&(~g)).sum()),switch_ticks=int(flips.sum()),correct_switch_count=int(((pf==g)&flips).sum()),teacher_phase_zero_agreement=float(((f[:,:,6]>0)==g).mean()),mean_second_launch=float(np.mean(cut)))
    write(root/'command_validation.json',dict(scope='Unseen source-validation start 42 in each familiar task. Deterministic model-decided second launch on 24 recorded ticks; teacher-forced actual previous native action and live measured proprio, predicts each native command under the held token. Counts can repeat time points across registered overlapping windows. No candidate updates or selection.',models=metrics,actual_event_support=physical_events,protocol=sha(root/'protocol.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cold',type=Path);p.add_argument('assets',type=Path);a=p.parse_args();evaluate(a.root,a.cold,a.assets)
