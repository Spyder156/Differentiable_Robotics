"""Compare the action-conditioned geometric signal with actual hand curvature on the same timestamps."""
import json
import numpy as np
from scipy.stats import spearmanr
from study import ROOT,record
from predict import data

def corr(x,y):
    if len(x)<3 or np.std(x)<1e-10 or np.std(y)<1e-10:return None
    return float(spearmanr(x,y).statistic)

def erank(x):
    s=np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    if s.sum()==0:return 0.
    p=s/s.sum();p=p[p>1e-12];return float(np.exp(-np.sum(p*np.log(p))))
def summarize(split):
    d,_=data(split);N=len(d['id']);age=d['age'].astype(int);ii=np.arange(N)[:,None]
    delay=np.minimum(age[:,None],np.array([4,2,0]))
    ind=d['sensor_q'].shape[1]-1-delay;xyz=d['sensor_q'][ii,ind,:3];dp=np.diff(xyz,axis=1)
    m=np.linalg.norm(dp,axis=2);direc=dp/np.maximum(m[:,:,None],1e-8);hand=np.linalg.norm(direc[:,1]-direc[:,0],axis=1)
    lang_group=np.array([s+'_'+str(t)for s,t in zip(d['suite'],d['task'])]);valid=(m>.001).all(1)
    tt=d['path'];dd=np.diff(tt,axis=1);norm=np.linalg.norm(dd,axis=2)
    estimate=dd/np.maximum(norm[:,:,None],1e-5);rebuilt=np.linalg.norm(estimate[:,1]-estimate[:,0],axis=1);assert np.allclose(rebuilt,d['bend'],atol=2e-6)
    pairs=[]
    for group in set(lang_group):
        mask=valid&(lang_group==group);z=corr(d['bend'][mask],hand[mask])
        if z is not None:pairs.append(z)
    return dict(exact=N,physical_both_chords_over_1mm=int(valid.sum()),learned_both_chords_over_normalization_epsilon=int((norm>1e-5).all(1).sum()),
        learned_turn_vs_hand_turn_spearman_all_moving=corr(d['bend'][valid],hand[valid]),within_instruction_median_spearman=float(np.median(pairs))if pairs else None,
        learned_turn_vs_mean_hand_travel=corr(d['bend'],m.mean(1)),learned_turn_vs_jaw_motion=corr(d['bend'],np.linalg.norm(d['sensor_q'][:,-1,-2:]-d['sensor_q'][:,-5,-2:],axis=1)),
        mixed_scene_effective_rank=erank(d['mixed']),signed_vector_effective_rank=erank(d['delta']),unique_interpretation='Finite chords use the same plan ages as the frozen gate; moving subset requires both actual XYZ chords longer than 1 mm. Correlations are descriptive and do not identify what the encoder causally used.')
if __name__=='__main__':
    record(ROOT/'physical_geometry.json',{s:summarize(s)for s in ('fit','validation','test')})
