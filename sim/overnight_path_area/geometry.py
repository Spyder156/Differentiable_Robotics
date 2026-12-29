"""Full oriented polygon area, invariant-kernel normalization and dual ridge."""
import hashlib,json
from pathlib import Path
import numpy as np


NAMES=('current','chord','area','chord_area','turn','ordered')


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def save(path,val):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(val,indent=2,allow_nan=False));tmp.replace(path)


def read(p):return json.loads(p.read_text())


def unit(v):
    norm=np.linalg.norm(v,axis=1,keepdims=True)
    return np.divide(v,norm,out=np.zeros_like(v),where=norm>1e-8)


def coordinates(p):
    p=np.ascontiguousarray(p,dtype='d')
    d=np.diff(p,axis=1);s=p[:,:-1]-p[:,:1]
    L=np.linalg.norm(d,axis=-1).sum(1)
    A=s.transpose(0,2,1)@d
    i,j=np.triu_indices(p.shape[-1],1)
    a=.5*(A[:,i,j]-A[:,j,i])
    area=np.divide(a,L[:,None]**2,out=np.zeros_like(a),where=L[:,None]>1e-8)
    return dict(area=area,chord=p[:,-1]-p[:,0],current=p[:,-1],ordered=p.reshape(len(p),-1),
                turn=unit(p[:,-1]-p[:,p.shape[1]//2])-unit(p[:,p.shape[1]//2]-p[:,0]))


def algebra():
    box=np.array([[[0,0],[1,0],[1,1],[0,1],[0,0]]],dtype=float)
    def A(x):return coordinates(x)['area']
    assert np.allclose(A(box),1/16) and np.allclose(A(box[:,::-1]),-A(box))
    split=np.concatenate([np.stack([box[:,:-1],(box[:,:-1]+box[:,1:])/2],axis=2).reshape(1,-1,2),box[:,-1:]],1)
    assert np.allclose(A(box),A(split))
    assert np.array_equal(A(np.zeros((2,9,192))),np.zeros((2,18336)))
    line=np.arange(9.)[None,:,None]*np.array([1.,2.,4.])[None,None]
    assert np.array_equal(A(line),np.zeros((1,3)))
    rng=np.random.default_rng(69);p=rng.normal(size=(7,9,192));rot=np.linalg.qr(rng.normal(size=(192,192)))[0]
    old,new=coordinates(p),coordinates(p@rot)
    errors={}
    for k in ('area','chord','current','ordered','turn'):
        aa=old[k]@old[k].T;bb=new[k]@new[k].T
        errors[k]=float(np.max(np.abs(aa-bb)))
        assert np.allclose(aa,bb,rtol=1e-10,atol=1e-10)
    assert np.allclose(A(3*p+2),A(p)) and np.allclose(A(p[:,::-1]),-A(p))
    return dict(rectangle=float(A(box).item()),upper_planes=18336,rotation_kernel_max_abs=errors,
                reversal=True,subdivision=True,translation=True,scale_invariant_area=True,static=True)


def basis(x):
    cols=coordinates(x);out={};normalized={}
    for k,v in cols.items():
        mean=v.mean(0);center=v-mean;scale=np.sqrt(np.mean(np.sum(center**2,1)))
        normalized[k]=center/max(1e-12,scale);out['mean_'+k]=mean;out['scale_'+k]=scale
    return out,normalized


def fit(x,y):
    assert x.shape==(60,9,192) and y.shape==(60,)
    model,normalized=basis(x)
    model.update(x=x,bias=np.mean(y))
    gram={k:v@v.T for k,v in normalized.items()};gram['chord_area']=(gram['chord']+gram['area'])/2
    for k,K in gram.items():
        model['coef_'+k]=np.linalg.solve(K+np.eye(len(y)),y-y.mean())
    return model


def predict(model,x):
    inputs=coordinates(x);source=coordinates(model['x']);gram={}
    for k,v in inputs.items():
        mean=model['mean_'+k];scale=max(1e-12,float(model['scale_'+k]))
        gram[k]=((v-mean)/scale)@((source[k]-mean)/scale).T
    gram['chord_area']=(gram['chord']+gram['area'])/2
    return {k:K@model['coef_'+k]+float(model['bias']) for k,K in gram.items()}
