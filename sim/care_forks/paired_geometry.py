"""Test how much a turn predicts after matching the actual scene and decision time."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from study import ROOT,record,digest
from predict import data
from report import interval

def register():
    record(ROOT/'paired_geometry_protocol.json',dict(registered_from='first source27, before validation or test',program=digest(Path(__file__)),
        primary='One quiet–sharp pair per initial physical scene only when both exact and reached, bracketed by realized bend rank <=.25 and >=.75, at same motor plan age and absolute time difference <=20 native controls. A fallback that fails its registered rank is excluded from this pair, retained in general table. Report all unmatched source and test scenes by coverage. Paired difference in any-change rate and slow alone changes, or help/harm. Binary sign test conditional on discordance. Confidence interval by instruction resampling, plus raw observed timing gaps.',
        secondary='Relaxations in fixed order: same-age (unlimited time gap), nearby time20 without age match, all same-scene sharp/quiet. Natural weighted confounding possible. No model fit or new native selection; this audit cannot establish that curvature causes a need to act.'),True)

def pair(split):
    d,y=data(split);records=[]
    lookup={id:i for i,id in enumerate(d['id'])}
    for scene in sorted(set(d['scene'])):
        q=lookup.get(scene+'_quiet');s=lookup.get(scene+'_sharp')
        if None in (q,s):continue
        records.append(dict(scene=scene,instruction=str(d['suite'][q])+'_'+str(d['task'][q]),age_q=int(d['age'][q]),age_s=int(d['age'][s]),
          time_q=int(d['fork'][q]),time_s=int(d['fork'][s]),rank_q=float(d['rank'][q]),rank_s=float(d['rank'][s]),bend_q=float(d['bend'][q]),bend_s=float(d['bend'][s]),
          quiet=y[q].astype(int).tolist(),sharp=y[s].astype(int).tolist()))
    result={}
    for method in ('same_age_time20','same_age','time20','all_scenes'):
        use=[r for r in records if r['rank_q']<=.25 and r['rank_s']>=.75 and
           (method not in ('same_age_time20','same_age')or r['age_q']==r['age_s']) and
           (method not in ('same_age_time20','time20')or abs(r['time_q']-r['time_s'])<=20)]
        if not use:result[method]={'n':0};continue
        g=np.array([r['instruction']for r in use]);qs=np.array([r['quiet']for r in use]);ss=np.array([r['sharp']for r in use])
        row=dict(n=len(use),instructions=len(set(g)),time_gap_mean=float(np.mean([abs(r['time_q']-r['time_s'])for r in use])),
            rank_means=[float(np.mean([r['rank_'+v]for r in use]))for v in ('q','s')])
        for metric in ('any_difference','slow_difference','pace_difference','slow_help','slow_harm'):
            def event(y):
                if metric=='any_difference':return np.ptp(y,axis=1)
                if metric=='pace_difference':return np.ptp(y[:,[0,1,3]],axis=1)
                if metric=='slow_difference':return np.abs(y[:,1]-y[:,0])
                return (y[:,1]>y[:,0] if metric=='slow_help'else y[:,1]<y[:,0]).astype(int)
            a,b=event(qs),event(ss);delta=b-a;wins=int((delta>0).sum());loss=int((delta<0).sum())
            row[metric]=dict(quiet=int(a.sum()),sharp=int(b.sum()),greater=wins,less=loss,mean=float(delta.mean()),
                interval=interval(delta,g),discordant_sign_p=float(binomtest(wins,wins+loss).pvalue)if wins+loss else 1.)
        result[method]=row
    return dict(pairs=records,summary=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','score']);a=p.parse_args();register()
    if a.mode=='score':
        assert (ROOT/'test/release/verified.json').is_file()
        record(ROOT/'paired_geometry.json',{s:pair(s)for s in ('fit','validation','test')})
