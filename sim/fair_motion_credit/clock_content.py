"""Check actual clock decisions against age alone on reached, eligible native observations."""
import json
import numpy as np
import torch

from protocol import ROOT,digest,record


def rates(tapes):
    counts=np.zeros(21,dtype=int);cuts=np.zeros_like(counts)
    for t in tapes:
        launch=np.r_[0,np.cumsum(t['intervals'])].astype(int)
        n=t['steps'];obs=np.arange(1,n)
        assert len(launch)==t['calls'] and max(launch)<n
        prev=launch[np.searchsorted(launch,obs,side='left')-1]
        age=obs-prev;eligible=(age>=3)&(age<20)
        counts+=np.bincount(age[eligible],minlength=21)
        cuts+=np.bincount(age[eligible&np.isin(obs,launch)],minlength=21)
    return counts,cuts


def agreement(real,chosen):
    table=np.bincount(2*real.astype(int)+chosen.astype(int),minlength=4)
    tn,fp,fn,tp=table
    sensitivity=tp/(tp+fn) if tp+fn else None
    specificity=tn/(tn+fp) if tn+fp else None
    return dict(eligible=len(real),real_cuts=int(real.sum()),approximate_cuts=int(chosen.sum()),
                true_cuts_captured=int(tp),missed_real_cuts=int(fn),extra_cuts=int(fp),
                agreement=float((tp+tn)/len(real)),sensitivity=sensitivity,specificity=specificity,
                balanced_accuracy=(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None)


def run(root=ROOT):
    variants=[(s,m,root/'native'/('joint_binary_'+m+'_11'),root/'models'/('joint_binary_'+m+'_11')) if s=='source_selected'
              else(s,m,root/'fullstep/native'/('full_'+m),root/'fullstep/models'/('full_'+m))
              for s in ('source_selected','full_240') for m in ('direct','turn')]
    if (root/'mature/verified.json').exists():
        variants += [('mature_60_'+c,m,root/'mature/native'/(c+'_'+m),root/'mature/fits'/(c+'_'+m+'_11'))
                     for c in ('true','masked')for m in ('direct','turn')]
    outputs={}
    for stage,mode,paths,fit in variants:
        leg=fit.with_suffix('.json');ck=fit.with_suffix('.pt')
        files=sorted(paths.glob('*.npz'));expected=40 if stage.startswith('mature_')else 80
        if len(files)!=expected or not(leg.exists() and ck.exists()):continue
        meta=json.loads(leg.read_text())
        cnt,cut=rates(meta['rate']['episodes']);prior=cut.sum()/cnt.sum()
        source_hazard=np.divide(cut,cnt,out=np.full(21,prior),where=cnt>0)
        weights=torch.load(ck,map_location='cpu',weights_only=True)['state']
        offset=float(weights['offset']);cutoff=meta['rate']['threshold']
        ages=[];calls=[];scores=[];age_only=[];counts=[]
        for p in files:
            with np.load(p)as z:
                assert np.isclose(float(z['threshold']),cutoff,rtol=0,atol=1e-6)
                age=z['pre_age'];u=z['utility'];eligible=np.isfinite(u);indices=np.flatnonzero(eligible)
                assert np.array_equal(eligible,(age>=3)&(age<20))
                true=np.isin(indices,z['launch']);assert np.array_equal(u[eligible]>cutoff,true)
                ages.append(age[eligible]);calls.append(true);scores.append(u[eligible]);counts.append(len(z['launch']))
        ages=np.concatenate(ages);calls=np.concatenate(calls);scores=np.concatenate(scores)
        bare=offset+.20*(ages-10);component=scores-bare
        per_age={str(a):dict(observations=int((ages==a).sum()),refreshes=int(calls[ages==a].sum()),
                    component_sd=float(component[ages==a].std())) for a in np.unique(ages)}
        outputs[stage+'/'+mode]=dict(starts=expected,paid_plans=sum(counts),source=meta['sha256'],
             threshold=cutoff,offset=offset,source_calibration=digest(leg),source_at_risk=cnt.tolist(),source_cuts=cut.tolist(),
             source_prevalence=prior,source_majority=agreement(calls,source_hazard[ages]>.5),
             source_balanced=agreement(calls,source_hazard[ages]>prior),zero_path_term=agreement(calls,bare>cutoff),
             per_age=per_age,eligible_without_source_age=int((cnt[ages]==0).sum()))
    record(root/'clock_content.json',dict(policies=outputs,scope='Exploratory diagnostic on previously scored autonomous trajectories. No terminal outcomes enter this computation. The source age classifier uses each model’s own 30 validation tapes. All decisions occur on the same reached histories as the deployed policy. Forced min/max-age launches and the reset query are excluded from classification; paid_plans includes them. The source-majority rule refreshes above risk one half. The class-balanced rule refreshes above the source eligible refresh prevalence. The zero-path test keeps the learned offset, source threshold and explicit elapsed-age term, and drops the full context-dependent dot product. The latter can encode age and held-plan state too. Decisions differing at a reached history do not measure the physical return of deploying the substitute throughout.'))


if __name__=='__main__':
    run()
