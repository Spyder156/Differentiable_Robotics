"""Exact legality and probability of illustrative schedules; no robot endpoints or fitted scores."""
import math
from fit import R,dump
from model import episode_feasible,episode_compositions
def check(horizon,gaps):
    total=horizon//10;assert len(gaps)==total and sum(gaps)==horizon and min(gaps)>=1 and max(gaps)<=100
    starts={0};tick=0
    for width in gaps[:-1]:tick+=width;starts.add(tick)
    last=0;left=total-1;logmass=0.
    for t in range(1,horizon):
        yes,no=episode_feasible(horizon,t,t-last,left);selected=yes if t in starts else no
        assert selected>0 and yes+no>0
        logmass+=math.log(selected)-math.log(yes+no)
        if t in starts:left-=1;last=t
    expected=-math.log(episode_compositions(horizon,total))
    assert left==0 and abs(logmass-expected)<1e-9
    return dict(gaps=gaps,neutral_logmass=logmass,absolute_logmass_error=abs(logmass-expected))
def with_prefix(horizon,prefix):
    n=horizon//10-len(prefix);left=horizon-sum(prefix);g,r=divmod(left,n)
    return prefix+[g+1]*r+[g]*(n-r)
if __name__=='__main__':
    out={}
    for H in (220,280,300,520):
        out[str(H)]={name:check(H,with_prefix(H,p)) for name,p in [('five_then_fifty',[5,50]),('one_then_hundred',[1,100]),('periodic',[10,10])]}
    dump(R/'wide/profiles/schedule_algebra.json',dict(scope='mathematical support under the neutral (zero-logit) prior; actual learned physical schedules are independently measured',audit=out))
