"""Recorded demonstration schedule and dynamic-programming placement controls."""
import hashlib
import numpy as np


def stable(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')


def origin_schedule(table,n,threshold,adaptive):
    starts=[0]
    for t in range(1,n):
        age=t-starts[-1]
        cut=(age==20 or age>=3 and table[t,age]>threshold)if adaptive else age==10
        if cut:starts.append(t)
    return np.array(starts,int)


def local_cost(truth,plan):
    n=len(truth);ix=(np.arange(n)[:,None]+np.arange(20)).clip(max=n-1)
    arm=np.abs(plan[:,:,:6]-truth[ix,:6]).mean(-1).astype('d')
    jaw=(plan[:,:,6]!=truth[ix,6]).astype('d')
    return arm,jaw


def score_schedule(arm,jaw,truth,starts):
    n=len(arm);ticks=np.arange(n);origin=starts[np.searchsorted(starts,ticks,side='right')-1];age=ticks-origin
    affirm=np.zeros(n,bool);affirm[starts]=True
    cover=np.convolve(affirm.astype('i'),np.ones(3,'i'),mode='full')[:n]>0
    flips=np.flatnonzero(truth[1:,6]!=truth[:-1,6])+1
    return dict(arm=float(arm[origin,age].mean()),jaw=float(1-jaw[origin,age].mean()),combined=float((arm[origin,age]+.35*jaw[origin,age]).mean()),
                calls=len(starts),switches=len(flips),anticipated=int(cover[flips].sum()),ticks=n)


def oracle(arm,jaw,k):
    n=len(arm);cum=np.column_stack((np.zeros(n),np.cumsum(arm+.35*jaw,axis=1)))
    best=np.full((k+1,n+1),np.inf);best[0,0]=0
    for count in range(1,k+1):
        for length in range(3,21):
            best[count,length:n+1]=np.minimum(best[count,length:n+1],best[count-1,:n+1-length]+cum[:n+1-length,length])
        # Final censored piece may have only one or two controls.
        for length in (1,2):best[count,n]=min(best[count,n],best[count-1,n-length]+cum[n-length,length])
    assert np.isfinite(best[k,n]);return float(best[k,n]/n)


def compare(truth,plan,starts,uid):
    arm,jaw=local_cost(truth,plan);n=len(truth);gaps=np.diff(starts);real=score_schedule(arm,jaw,truth,starts)
    samples=[]
    for i in range(8):
        rng=np.random.default_rng(stable(f'fair-motion-gap-placebo/{uid}/{i}'))
        alt=np.r_[0,np.cumsum(rng.permutation(gaps))].astype(int);assert alt[-1]==starts[-1]
        samples.append(score_schedule(arm,jaw,truth,alt))
    mu={k:float(np.mean([x[k]for x in samples]))for k in samples[0]}
    return dict(own=real,fixed=score_schedule(arm,jaw,truth,np.arange(0,n,10)),same_gaps=mu,
                oracle=oracle(arm,jaw,len(starts)),starts=starts.tolist(),last_tail=int(n-starts[-1]))
