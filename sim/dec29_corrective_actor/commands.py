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
    metrics={}
    for tag in ('expert','validation_mixed'):
        data=ds.materialize(('validation',tag));metrics[tag]={}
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
                    metrics[tag][k]=dict(windows=len(p),ticks=int(g.size),xyz_native_mae=float(z[:,:,:3].mean()),wrist_native_mae=float(z[:,:,3:].mean()),signed_gripper_accuracy=float((pf==g).mean()),close_ticks=int(g.sum()),open_ticks=int((~g).sum()),correct_close=int((pf&g).sum()),correct_open=int(((~pf)&(~g)).sum()),switch_ticks=int(flips.sum()),correct_switch_count=int(((pf==g)&flips).sum()),teacher_phase_zero_agreement=float(((f[:,:,6]>0)==g).mean()),mean_second_launch=float(np.mean(cut)))
    write(root/'command_validation.json',dict(scope='Unseen source-validation start 42 in each familiar task. Deterministic model-decided second launch on 24 recorded ticks; teacher-forced actual previous native action and live measured proprio, predicts each native command under the held token. Counts can repeat time points across registered overlapping windows. No candidate updates or selection.',models=metrics,protocol=sha(root/'protocol.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cold',type=Path);p.add_argument('assets',type=Path);a=p.parse_args();evaluate(a.root,a.cold,a.assets)
