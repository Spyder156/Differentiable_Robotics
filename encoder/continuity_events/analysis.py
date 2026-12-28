"""Compute source-selected comparisons, threshold-free event discrimination and task-paired intervals."""
import argparse,json,time
from pathlib import Path
import numpy as np
from core import SEEDS,sha,write

def ap(pred,gt):
    positives=gt.sum()
    if not positives:return None
    order=np.argsort(-pred,kind='stable');v=pred[order];c=gt[order].cumsum();end=np.flatnonzero(np.r_[v[1:]!=v[:-1],True])
    cc=c[end];return float(np.sum(np.diff(np.r_[0,cc])*cc/(end+1))/positives)
def rank_file(root,name,condition,labels):
    with np.load(root/'predictions'/(name+'_'+condition+'.npz')) as f:
        ids=f['ids'];lens=f['length'];p=f['switch'].astype('float32')
    task={};pos=0
    for uid,n in zip(ids,lens):
        t,ev=labels[int(uid)];n=int(n);assert len(ev)==n
        loose=np.stack([np.convolve((ev==d).astype(int),np.ones(5,dtype=int),mode='same')>0 for d in (1,2)],1)
        target=np.stack([ev==1,ev==2],1);task.setdefault(str(t),[]).append((p[pos+1:pos+n,1:],target[1:],loose[1:]));pos+=n
    out={}
    for k,rows in task.items():
        prob,gt,loose=[np.concatenate([r[i] for r in rows]) for i in range(3)]
        vals={}
        for target,key in [(gt,'AP_exact'),(loose,'AP_near')]:
            prs=[v for d in range(2) if (v:=ap(prob[:,d],target[:,d])) is not None]
            vals[key]=float(np.mean(prs)) if prs else None;vals[key+'_prevalence']=float(target.mean(0).mean())
        out[k]=vals
    return out
def interval(arr):
    v=np.array(arr,dtype=float);v=v[np.isfinite(v)]
    if not len(v):return None
    rng=np.random.default_rng(81291);draw=rng.integers(len(v),size=(16000,len(v)))
    return dict(mean=float(v.mean()),ci95=np.quantile(v[draw].mean(1),[.025,.975]).tolist(),tasks=len(v))
def score(root,part):
    lock=json.loads((root/'fit_lock.json').read_text());test=json.loads((root/(part+'_lock.json')).read_text());assert test['fit']==sha(root/'fit_lock.json')
    modes={'vision':['raw','slow4','best_slow','dual','innovation'],'proprio':['state','raw','slow4','best_slow','dual','innovation']}
    design=json.loads((root/'data/design.json').read_text());labels={}
    for row in design['splits']['unseen']:
        with np.load(root/'data/episodes'/row['file']) as f:g=f['a'][:,6]>=0
        ev=np.zeros(len(g),dtype=np.int8);i=np.flatnonzero(g[1:]!=g[:-1])+1;ev[i]=np.where(g[i],1,2);labels[row['id']]=(row['task'],ev)
    res={};inputs={};episode_info={};archive={}
    for n,h in test['result'].items():
        p=root/('test_'+part)/(n+'.json');assert sha(p)==h
        base=json.loads(p.read_text());archive[n]=base
        for c,v in base.items():
            if part=='main' and c in ('clean','lag2'):
                rank=rank_file(root,n,c,labels)
                for t,d in v['tasks'].items():d.update(rank[t])
            by=v['by_episode'];gains=[r['gain_at_event'] for r in by if r['gain_at_event'] is not None]
            episode_info[n,c]=dict(tp=sum(r['tp'] for r in by),pred=sum(r['pred'] for r in by),events=sum(r['events'] for r in by),
                episodes=len(by),ticks=sum(r['n'] for r in by),gate_at_event=float(np.mean(gains)),gate_else=float(np.mean([r['gain_else'] for r in by])))
            inputs[n,c]=v['tasks']
    table={};comparisons={};baseconds=['clean','lag2'] if part=='main' else ['clean','jitter']
    def names(mo,me):
        return [lock['best_slow'][f'{mo}_{s}'] if me=='best_slow' else f'{mo}_{me}_{s}' for s in SEEDS]
    def array(mo,me,cond,field):
        ns=names(mo,me);return np.array([[np.nan if d[field] is None else d[field] for t,d in sorted(inputs[n,cond].items(),key=lambda z:int(z[0]))] for n in ns])
    fields=('f1','recall','precision','arm_error','native_arm_error','gripper_accuracy','matched_signed_lag','matched_timing_mae')+(('AP_exact','AP_near','AP_exact_prevalence','AP_near_prevalence') if part=='main' else ())
    def seedmean(arr):
        finite=np.isfinite(arr);return np.divide(np.nansum(arr,axis=0),finite.sum(0),out=np.full(arr.shape[1],np.nan),where=finite.sum(0)>0)
    def comp(mo,a,ca,b,cb):
        rr={}
        for k in fields:
            if k.startswith('AP') and (ca not in baseconds or cb not in baseconds):continue
            d=array(mo,a,ca,k)-array(mo,b,cb,k);est=interval(seedmean(d))
            if est:
                est['per_seed']=[float(np.nanmean(z)) if np.isfinite(z).any() else None for z in d]
                est['paired_task_values']=[float(v) if np.isfinite(v) else None for v in seedmean(d)]
            rr[k]=est
        return rr
    for mo,methods in modes.items():
        table[mo]={};comparisons[mo]={}
        for c in baseconds:
            table[mo][c]={}
            for me in methods:
                ns=names(mo,me);summary={}
                for k in fields:
                    v=array(mo,me,c,k);summary[k]=interval(seedmean(v))
                summary['counts_by_seed']=[episode_info[n,c] for n in ns]
                summary['selected_models']=ns
                table[mo][c][me]=summary
            for a,b in [('innovation','best_slow'),('innovation','raw'),('innovation','dual'),('innovation','slow4'),('best_slow','raw')]+([('innovation','state')] if mo=='proprio' else []):
                comparisons[mo][c+'__'+a+'__minus__'+b]=comp(mo,a,c,b,c)
        for me in methods:comparisons[mo][me+'__'+baseconds[1]+'__minus__clean']=comp(mo,me,baseconds[1],me,'clean')
        if part=='main':
            for cc in ['mask','old_innovation']:comparisons[mo]['innovation__clean__minus__'+cc]=comp(mo,'innovation','clean','innovation',cc)
            comparisons[mo]['raw__clean__minus__invert']=comp(mo,'raw','clean','raw','invert')
    result=dict(table=table,contrasts=comparisons,fit=sha(root/'fit_lock.json'),test=sha(root/(part+'_lock.json')),source=sha(Path(__file__)))
    write(root/(part+'_summary.json'),result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('part',choices=['main','pixel']);a=p.parse_args();score(a.root,a.part)
