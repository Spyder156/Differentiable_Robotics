"""Estimate cross-draw boundary reliability with paired task-cluster uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np
from collect import actual_cost,digest

TOL=1.e-7


class Clusters:
    def __init__(self,tasks):
        self.ids=np.unique(tasks);self.task=np.asarray(tasks)
        self.sample=np.random.default_rng(27121996).integers(len(self.ids),size=(10000,len(self.ids)))
    def means(self,x):
        return np.array([np.asarray(x)[self.task==task].mean() for task in self.ids])
    def stat(self,values,fun=None):
        vars=[self.means(v) for v in values];f=fun if fun is not None else lambda a:a
        point=float(f(*[v.mean() for v in vars]));draw=f(*[v[self.sample].mean(1) for v in vars])
        valid=np.isfinite(draw)
        return dict(estimate=point,task95=np.percentile(draw[valid],[2.5,97.5]).tolist(),bootstrap_valid=int(valid.sum()))
    def mean(self,x):return self.stat([x])
    def ratio(self,a,b):
        with np.errstate(divide='ignore',invalid='ignore'):
            return self.stat([a,b],lambda p,q:np.where(np.abs(q)>1e-12,p/q,np.nan))


def score(cost,choices,tasks):
    # cost[draw, window, second-launch phase]. Percentiles preserve the three paired draws in each task.
    n=cost.shape[1];ii=np.arange(n);cls=Clusters(tasks);base=cost[0];alt=cost[1:]
    best=base.argmin(1);best_new=alt.argmin(2);original_gain=base[:,2]-base[ii,best]
    gains=alt[:,:,2]-alt[:,ii,best];out_gain=gains.mean(0)
    new_headroom=(alt[:,:,2]-alt.min(2)).mean(0)
    agree=(best_new==best[None]).astype(float).mean(0)
    tie=(alt[:,ii,best]<=alt.min(2)+TOL).astype(float).mean(0)
    chance={};o_prob=np.eye(5)[best];new_prob=np.eye(5)[best_new].mean(0)
    chance['independent_marginal']=float(o_prob.mean(0)@new_prob.mean(0))
    chance['original_counts']=np.bincount(best,minlength=5).tolist();chance['independent_counts']=[np.bincount(v,minlength=5).tolist() for v in best_new]
    cm=np.zeros((5,5),dtype=int)
    for row in best_new:np.add.at(cm,(best,row),1)
    chance['confusion_both_redraws']=cm.tolist()
    a=base-base.mean(1,keepdims=True);b=alt-alt.mean(2,keepdims=True)
    ab=(b*a[None]).sum(2);ap=(a*a).sum(1);bp=(b*b).sum(2)
    corr=cls.stat([ab.mean(0),ap,bp.mean(0)],lambda xy,xx,yy:xy/np.sqrt(xx*yy))
    good=(ap[None]*bp)>1e-20
    percorr=np.divide(ab,np.sqrt(ap[None]*bp),out=np.full_like(ab,np.nan),where=good)
    allcenter=cost-cost.mean(2,keepdims=True);pair_energy=np.stack([(allcenter[i]*allcenter[j]).mean(1) for i,j in ((0,1),(0,2),(1,2))]).mean(0)
    total=np.square(allcenter).mean((0,2))
    cross=np.mean([cost[other,:,2]-cost[other,ii,((base+cost[training])*.5).argmin(1)] for training,other in [(1,2),(2,1)]],axis=0)
    # Stable tie handling is registered. Include a near-optimal diagnostic for small physical cost gaps.
    sorted0=np.sort(base,axis=1);gap=sorted0[:,1]-sorted0[:,0]
    oracle=dict(original_within_draw_gain=cls.mean(original_gain),independent_gain_from_original_winner=cls.mean(out_gain),
                fraction_original_gain_survives=cls.ratio(out_gain,original_gain),fraction_independent_headroom=cls.ratio(out_gain,new_headroom),
                independent_within_draw_headroom=cls.mean(new_headroom),original_best_exact=cls.mean(agree),original_best_tolerance=cls.mean(tie),
                same_or_adjacent=cls.mean((np.abs(best_new-best[None])<=1).mean(0)),within_window_centered_pearson=corr,
                per_window_pearson_median=float(np.nanmedian(percorr)),per_window_valid=int(good.sum()),
                cross_draw_signal_fraction=cls.ratio(pair_energy,total),double_draw_training_gain=cls.mean(cross),
                double_minus_single_gain=cls.mean(cross-out_gain),original_oracle_margin_median=float(np.median(gap)),
                original_numeric_ties=int(np.sum(gap<=TOL)),within_original_best_001=cls.mean((alt[:,ii,best]-alt.min(2)<=.001).mean(0)),marginals=chance)
    heads={}
    for name,chosen in choices.items():
        c=np.asarray(chosen,dtype=int);selected=cost[:,ii,c];ref=cost[:,:,2];gain=ref-selected
        condition=np.abs(gain[0])>TOL
        heads[name]=dict(indices_sha_consistency='Frozen original selections reused unchanged for all draws.',
                         mean_cost_per_draw=selected.mean(1).tolist(),gain_over_fixed8_per_draw=gain.mean(1).tolist(),
                         original_gain=cls.mean(gain[0]),new_gain=cls.mean(gain[1:].mean(0)),new_minus_original_gain=cls.mean(gain[1:].mean(0)-gain[0]),
                         fraction_original_windows_nonzero=float(condition.mean()),sign_agreement_nonzero_original=float(np.mean(np.sign(gain[1:,condition])==np.sign(gain[0,condition]))) if condition.any() else None,
                         redraw_oracle_agreement=cls.mean((c[None]==best_new).mean(0)))
    return dict(windows=n,task_clusters=len(cls.ids),draws=3,oracle=oracle,heads=heads,original_to_new_cost_gain_per_window=out_gain.tolist(),original_cost_gain_per_window=original_gain.tolist(),original_best=best.tolist(),independent_best=best_new.tolist())


def main(root):
    proto=json.loads((root/'registration.json').read_text())
    if digest(root/'code/analyze.py')!=proto['sources']['analyze.py']:raise ValueError('Analysis changed after registration')
    windows=proto['windows'];matrix=np.zeros((3,len(windows),5),dtype=np.float64);tasks=[];files={}
    for k,r in enumerate(windows):
        name=r['name'];tasks.append(r['task'])
        with np.load(root/'windows'/f'{name}.npz') as f:truth=f['action'].copy()
        for draw in range(3):
            p=root/'original'/f'{name}.npz' if draw==0 else root/'new_costs'/f'{name}_draw{draw}.npz'
            if draw==0 and digest(p)!=r['original_cost_sha256']:raise ValueError(name)
            with np.load(p) as f:
                if list(map(int,f['noise_seeds']))!=r['seeds'][str(draw)]:raise ValueError('Noise control changed')
                recomputed=actual_cost(f['plans'],truth,np.maximum(np.asarray(proto['source_action_std']),.001))
                if not np.allclose(f['cost'],recomputed,atol=1e-10,rtol=1e-9):raise ValueError('Stored plans do not reproduce actual cost')
                matrix[draw,k]=recomputed
            files[f'{name}_{draw}']=digest(p)
    result=score(matrix,proto['selections'],np.array(tasks));result.update(registration_sha256=digest(root/'registration.json'),verified_plans_per_draw=len(windows)*6,files=files)
    np.savez_compressed(root/'paired_costs.npz',cost=matrix,task=tasks,windows=[r['name'] for r in windows])
    p=root/'results.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(p)
    print('redraw audit',result['oracle']['fraction_original_gain_survives'],result['oracle']['within_window_centered_pearson'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();main(a.root)

