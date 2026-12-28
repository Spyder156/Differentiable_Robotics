"""Post-primary source-only diagnostic. Calibration never uses withheld expert cost or native reward."""
import json
from pathlib import Path
import numpy as np
import torch
import fit
from fit import Bank
from study import ROOT,PathActor,words,frozen,image,sha,dump
def phases(score,threshold,mode):
    if mode=='fixed':return np.full(len(score),4)
    return np.argmax(np.c_[score>=threshold,np.ones(len(score),bool)],axis=1)
def hazard(score):
    p=1/(1+np.exp(-np.clip(score,-40,40)));survival=np.cumprod(np.c_[np.ones(len(p)),1-p],axis=1)
    return survival*np.c_[p,np.ones(len(p))]
def row_bootstrap(diff,task):
    ids=np.unique(task);means=np.array([diff[task==k].mean() for k in ids]);gen=np.random.default_rng(29257)
    return dict(equal_instruction_mean=float(means.mean()),ci=np.percentile(means[gen.integers(0,len(means),(12000,len(means)))].mean(1),[2.5,97.5]).tolist())
@torch.inference_mode()
def evaluate(net,bank,lang,a):
    ids,o=bank.calib();scores=[];costs=[]
    for i in range(0,len(ids),24):
        ix=ids[i:i+24];c,s,_,_=net(bank.sample(ix,o[ix],lang,a),a);scores.append(s.cpu().numpy());costs.append(c.cpu().numpy())
    return np.concatenate(costs),np.concatenate(scores)
def measure(cost,score,task,mode,original,fit_threshold,constant):
    ids=np.arange(len(score));fixed=cost[:,4];prior=hazard(score);native=phases(score,original,mode);retuned=phases(score,fit_threshold,mode)
    # Circular within-instruction donor preserves the number and phase distribution of each task's hazard.
    d=ids.copy()
    for k in np.unique(task):
        g=ids[task==k]; d[g]=np.roll(g,-1)
    if mode=='fixed':prior=np.tile(np.eye(9)[4],(len(score),1))
    soft=(prior*cost).sum(1);donor=(prior[d]*cost).sum(1)
    calibrated_soft=(hazard(score-original)*cost).sum(1) if mode!='fixed' else fixed
    forms=dict(registered_hard=cost[ids,native],cost_fitted_hard=cost[ids,retuned],training_soft=soft,registered_threshold_soft=calibrated_soft,same_task_donor_soft=donor,fixed_ten=fixed,validation_best_constant=cost[:,constant],uniform=cost.mean(1),hindsight=cost.min(1))
    # Signed gain is comparator loss minus candidate loss; positive values favor the candidate.
    contrasts={key:row_bootstrap(forms[b]-forms[a],task) for key,a,b in [('cost_calibration_vs_registered','cost_fitted_hard','registered_hard'),('cost_calibration_vs_fixed','cost_fitted_hard','fixed_ten'),('soft_vs_uniform','training_soft','uniform'),('soft_vs_donor','training_soft','same_task_donor_soft'),('soft_vs_registered','training_soft','registered_hard')]}
    return dict(windows=len(cost),task_ids=np.unique(task).tolist(),loss={n:float(v.mean()) for n,v in forms.items()},task_cluster_contrasts=contrasts,
                registered_hist=np.bincount(native,minlength=9).tolist(),calibrated_hist=np.bincount(retuned,minlength=9).tolist(),changed=int((native!=retuned).sum()),
                soft_phase_mass=prior.mean(0).tolist(),soft_normalization_error=float(abs(prior.sum(1)-1).max()))
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');fit.DATA=Path('/workspace/dec29_source')
    reg=json.loads((ROOT/'protocol.json').read_text());spec=json.loads((ROOT/'inputs/design.json').read_text())['splits'];vis=image();lang=words()
    val=Bank(spec['validation'],vis);held=Bank(spec['unseen'],vis);out={}
    for seed in reg['seeds']:
        a=frozen(seed)
        for mode in ('geometry','direct','fixed'):
            name=f'{mode}_{seed}';p=ROOT/'models'/(name+'.pt');ck=torch.load(p,weights_only=True);st=ck['state']
            net=PathActor(mode,st['basis'],st['mean']).cuda().eval();net.load_state_dict(st)
            c,s=evaluate(net,val,lang,a);base=ck['threshold'];grid=np.unique(np.r_[np.linspace(-3.,3.,41),base])
            threshold=float(min(grid,key=lambda b:(c[np.arange(len(c)),phases(s,b,mode)].mean(),abs(b-base),b)))
            constant=int(np.argmin(c.mean(0)));validation=measure(c,s,val.task,mode,base,threshold,constant)
            # Both choices are sealed from source-validation arrays before reading this model's held-out cost.
            c,s=evaluate(net,held,lang,a)
            out[name]=dict(weights=sha(p),registered_threshold=base,calibrated_threshold=threshold,constant_phase=constant+6,validation=validation,
                            heldout=measure(c,s,held.task,mode,base,threshold,constant))
    dest=ROOT/'calibration';dest.mkdir(exist_ok=True)
    dump(dest/'summary.json',dict(protocol=sha(dest/'PROTOCOL.md'),code=sha(Path(__file__)),primary_registration=sha(ROOT/'protocol.json'),models=out))
if __name__=='__main__':main()
