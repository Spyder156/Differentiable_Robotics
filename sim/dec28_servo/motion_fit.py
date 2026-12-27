"""Calibrate a source-label matched optical differential control before independent native targets."""
from pathlib import Path
import json,sys
import numpy as np
from motion_pose import pixels,flow_vector
from protocol import save,sha


def load(cf,rows):
    out=[];truth=[];u,v=np.triu_indices(15,1)
    for r in rows:
        with np.load(cf/'scenes'/(r['key']+'.npz')) as f:
            imgs=np.concatenate([f['history'][-1:],f['rgb'].reshape(-1,224,224,3)]);fsmall=np.stack([pixels(im) for im in imgs]);q=np.concatenate([f['history_q'][-1:],f['q'][:,[3,7]].reshape(14,8)])
        q=np.c_[q[:,:3],np.abs(q[:,6]-q[:,7])]*1000
        for ix in np.array_split(np.arange(len(u)),15):
            out.append(flow_vector(fsmall[u[ix]],fsmall[v[ix]]));truth.append(q[v[ix]]-q[u[ix]])
    return np.concatenate(out),np.concatenate(truth)


def summary(pred,truth):
    d=pred-truth;ee=np.linalg.norm(d[:,:3],axis=1);jaw=np.abs(d[:,3]);return dict(mse=float(np.mean(d*d)),ee_mm=float(ee.mean()),jaw_mm=float(jaw.mean()),both5=float(((ee<=5)&(jaw<=5)).mean()))


def run(h):
    out=h/'dec28_servo/supervised_pose';cf=h/'dec28_straight/counterfactual';p=out/'motion_protocol.json';spec=dict(scope='Separate source-supervised image-Jacobian control on the same fresh 16 scenes and goal images as DINO-coordinate servo. Registration follows the source-only DINO displacement diagnosis and precedes every native goal result for this panel. Unchanged previous arms. No target-state tuning.',
       input='One current and one target exterior RGB. Symmetric RGB spatial gradient, target-minus-current temporal derivative, local brightness-motion normal equations in 12×12 and 6×6 cells, plus signed regional appearance changes. No tracks, simulator labels at inference, cross-episode alignment, robot-state input or registration against test candidate futures. The shared physical action catalog and camera-only current jaw estimate are identical to DINO-coordinate servo.',
       train='Use all 105 unordered pairs of 15 measured images per one source state, with physical xyz/jaw change as the outcome. Features are antisymmetric; zero intercept ridge with scale and shrinkage calibrated on disjoint source layouts. Qualification requires lower overall validation MSE versus zero movement. A second fused predictor can be explored later but is outside this protocol.',
       previous=sha(out/'protocol.json'),code=sha(Path(__file__)),features=sha(Path(__file__).with_name('motion_pose.py')))
    if p.exists():assert json.loads(p.read_text())==spec
    else:save(p,spec)
    if (out/'motion_fit.json').exists():raise FileExistsError('Motion fit is frozen')
    rows=json.loads((cf/'protocol.json').read_text())['rows'];X,y=load(cf,[r for r in rows if r['split']=='train']);V,vy=load(cf,[r for r in rows if r['split']=='validation'])
    sd=np.sqrt((X*X).mean(0)).clip(.0003);X/=sd;V/=sd;G=X.T@X;B=X.T@y;G=G.astype('d');B=B.astype('d');ts=np.trace(G)/len(G);quality={};best=float('inf');zero=summary(vy*0,vy)
    for a in (.001,.01,.1,1.,10.):
        coef=np.linalg.solve(G+a*ts*np.eye(len(G)),B).astype('f');m=summary(V@coef,vy);quality[str(a)]=m
        if m['mse']<best:best=m['mse'];chosen=coef;strength=a
    np.savez(out/'motion.npz',sd=sd,coef=chosen);save(out/'motion_fit.json',dict(selected=strength,validation=quality,zero=zero,qualified=bool(best<zero['mse']),calibration_n=len(vy),samples=len(y),weights=sha(out/'motion.npz'),protocol=sha(p)))


if __name__=='__main__':run(Path(sys.argv[1]))
