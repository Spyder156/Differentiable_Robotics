"""Single source-mask appearance matching with translated and slightly scaled RGB/edge templates."""
import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve


def channels(im):
    x=im.astype(np.float32)/255.
    lum=x@np.array([.30,.59,.11],np.float32)
    gx,gy=nd.sobel(lum,axis=1)/4.,nd.sobel(lum,axis=0)/4.
    return np.concatenate([nd.gaussian_filter(x,(.65,.65,0)),(.9*np.hypot(gx,gy))[...,None]],axis=2)


def pixel(P,K,E,flip):
    c=np.linalg.inv(E)@np.r_[P,1.];v=K@c[:3];uv=v[:2]/v[2]
    return np.where(flip,255-uv,uv)


def ray_plane(uv,K,E,flip,z):
    uv=np.where(flip,255-uv,uv)
    ray=E[:3,:3]@np.linalg.solve(K,np.r_[uv,1.])
    return E[:3,3]+ray*((z-E[2,3])/ray[2])


def estimate(source,query,flip):
    mask=source["mask"].astype(bool);yy,xx=np.where(mask);ctr=np.array([xx.mean(),yy.mean()]);ss=channels(source["img"]);q=channels(query)
    mi=np.maximum([yy.min()-3,xx.min()-3],0);hi=np.minimum([yy.max()+4,xx.max()+4],256);i,j=mi
    region=np.s_[i:hi[0],j:hi[1]]
    weight=(mask*.72+nd.binary_dilation(mask,iterations=2)*.28)[region].astype(np.float32)
    color=ss[region];best=None
    for scale in (.84,1.,1.16):
        s=nd.zoom(color,(scale,scale,1),order=1);w=nd.zoom(weight,scale,order=1);den=float(w.sum())
        def corr(f,t):return fftconvolve(f,t[::-1,::-1],mode="valid")
        sq=corr(np.sum(q*q,axis=2),w)+float((s*s*w[...,None]).sum())
        for k in range(q.shape[2]):sq-=2*corr(q[:,:,k],s[:,:,k]*w)
        off=(ctr-np.array([j,i]))*scale
        ry,rx=np.indices(sq.shape);dx=rx+off[0]-ctr[0];dy=ry+off[1]-ctr[1]
        score=sq/max(den,1)+.0015*(dx*dx+dy*dy)/(50**2)
        score[(abs(dx)>88)|(abs(dy)>78)]=np.inf
        y,x=np.unravel_index(np.argmin(score),score.shape)
        if best is None or score[y,x]<best[0]:best=(float(score[y,x]),np.array([x,y])+off,scale)
    loc=best[1];height=float(source["q"][int(source["grasp"]),2]);K,E=source["K"],source["E"]
    delta=ray_plane(loc,K,E,flip,height)-ray_plane(ctr,K,E,flip,height);norm=np.linalg.norm(delta[:2])
    if norm>.18:delta=delta*.18/norm
    delta[2]=0
    return dict(delta=delta,source_pixel=ctr,current_pixel=loc,scale=best[2],distance=best[0])


def weight(t,source):
    g=int(source["grasp"]);up=int(source["lift"]);release=int(source["release"])
    # Move the reference smoothly towards the observed target before closing, then back towards the demonstrated receiver.
    ramp=np.clip((t-max(0,g-58))/max(1,min(36,g-12)),0,1)
    back=1-np.clip((t-up-5)/max(12,release-up-5),0,1)
    x=min(ramp,back)
    return x*x*(3-2*x)
