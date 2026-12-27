"""Learn which visual motor errors generalize across controlled alternatives at the same state."""
from pathlib import Path
import json,sys
import numpy as np
from adaptive import nearby
from adaptive_fit import load
from protocol import sha,save


def kalman(sigma,idx,noise):
    ids=np.arange(idx*7,(idx+1)*7);cross=sigma[:,ids];innovation=sigma[np.ix_(ids,ids)]+np.eye(7)*noise
    return np.linalg.solve(innovation,cross.T).T


def run(hdd):
    r=hdd/'dec28_servo/adaptive';dest=r/'covariance_protocol.json'
    design=dict(scope='Source-only extension frozen before any adaptive native endpoint. The fitted naive rank-one gain is zero. Preserve those original results and add two same-source, same-budget controllers.',
                arms=['local_conditional','local_permuted_conditional'],cohort=sha(r/'protocol.json'),
                hypothesis='A short visual error can predict a different response for the next time interval. Fit a joint covariance of actual seven-way four/eight-tick source camera displacements, grouped within each common physical fork, around a leave-one-state-out local mean. Infer a posterior mean of local action effects from each observed error and reduce posterior uncertainty after each update. A separately calibrated negative control permutes state assignment independently per command while preserving that command’s two real phases and marginal distribution.',
                calibration='Using source validation only, minimize equal relative error over observed-action repeat and other same-state commands after seeing one action. Grid covariance shrinkage .05/.3/.7 and measurement noise .1/.5/2/8 times mean retained variance. Identity/covariance conditional gains never use test targets or robot poses. Nonzero control is evaluated even if ordinary rank-one adaptation fails. Evaluation same fresh 16-task, 2-start normal/distorted physical panel, matched local mean/planner/4×4 controls. All ten arms are physically run.',code=sha(Path(__file__)))
    if dest.exists():assert json.loads(dest.read_text())==design
    else:save(dest,design)
    if (r/'covariance_fit.json').exists():raise FileExistsError('Already locked')
    h=hdd/'dec28_straight';rows=json.loads((h/'counterfactual/protocol.json').read_text())['rows']
    with np.load(r/'jacobian.npz') as f:z,e,sd,w,k=f['starts'],f['effects'],f['sd'],f['transform'],int(f['k'])
    v,t=load(h,[x for x in rows if x['split']=='validation'],w);vm=np.stack([e[nearby(s,z,sd,k)].mean(0) for s in v]);vr=t-vm
    residual=[]
    for i,point in enumerate(z):
        eligible=np.arange(len(z))!=i;zs=z[eligible];es=e[eligible];mu=es[nearby(point,zs,sd,k)].mean(0);residual.append(e[i]-mu)
    residual=np.array(residual);permuted=residual.copy();rng=np.random.default_rng(561828)
    for a in range(7):permuted[:,a]=residual[rng.permutation(len(z)),a]
    candidates={};params={};pack={}
    for name,data in [('paired',residual),('permuted',permuted)]:
        flat=data.reshape(len(data),-1);cov=np.cov(flat.T);scale=float(np.trace(cov)/len(cov));ans=[]
        for shrink in (.05,.3,.7):
            c=(1-shrink)*cov+shrink*np.diag(np.diag(cov))
            for r_scale in (.1,.5,2.,8.):
                noise=r_scale*scale;same=[];other=[];base_s=[];base_o=[]
                for a in range(7):
                    K=kalman(c,2*a,noise);adj=(vr[:,a,0]@K.T).reshape(len(t),7,2,7);post=vr-adj;mask=np.arange(7)!=a
                    same.append(np.mean(post[:,a,1]**2));other.append(np.mean(post[:,mask,0]**2));base_s.append(np.mean(vr[:,a,1]**2));base_o.append(np.mean(vr[:,mask,0]**2))
                qs=float(np.mean(same)/np.mean(base_s));qo=float(np.mean(other)/np.mean(base_o));ans.append(dict(shrink=shrink,ratio=r_scale,noise=noise,same_relative_mse=qs,other_relative_mse=qo,objective=(qs+qo)/2))
        best=min(ans,key=lambda p:p['objective']);params[name]=best;candidates[name]=ans
        pack[name+'_cov']=((1-best['shrink'])*cov+best['shrink']*np.diag(np.diag(cov))).astype('f');pack[name+'_noise']=np.float32(best['noise'])
    np.savez(r/'posterior.npz',**pack);save(r/'covariance_fit.json',dict(registered=sha(dest),frozen=sha(r/'posterior.npz'),candidates=candidates,chosen=params))


if __name__=='__main__':run(Path(sys.argv[1]))
