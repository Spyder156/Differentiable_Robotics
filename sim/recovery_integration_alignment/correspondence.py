"""Spatial correspondence conditioned on a physical point in the issued source action."""
import cv2
import numpy as np
from PIL import Image


def softmax(x,axis=-1):
    e=np.exp(x-x.max(axis=axis,keepdims=True))
    return e/e.sum(axis=axis,keepdims=True)


def embed_image(image):
    im=np.asarray(Image.fromarray(image).resize((128,128),Image.Resampling.BICUBIC),dtype=np.float32)/255
    gray=im@np.array([.299,.587,.114],np.float32)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/4
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/4
    edge=np.hypot(gx,gy)
    rgb=cv2.GaussianBlur(im,(3,3),.55)
    return np.ascontiguousarray(np.dstack((rgb,edge)))


def physical_grid(hand,K,E):
    cam=np.linalg.solve(E,np.r_[hand,1.])
    hom=K@cam[:3];center=hom[:2]/hom[2]
    center[0]=255-center[0]
    axis=np.arange(-44,45,2)
    dy,dx=np.meshgrid(axis,axis,indexing="ij")
    pixel_shifts=np.stack((dx,dy),-1).reshape(-1,2)
    uv=center[None]+2*pixel_shifts
    uv[:,0]=255-uv[:,0]
    rays=(E[:3,:3]@np.linalg.solve(K,np.c_[uv,np.ones(len(uv))].T)).T
    coords=E[:3,3]+rays*((hand[2]-E[2,3])/rays[:,2,None])
    shifts=coords-hand
    shifts[:,2]=0
    projected=(center+.5)/2-.5
    return projected,pixel_shifts,shifts.astype("f")


def features(reference,live,hand,K,E):
    src=embed_image(reference);current=embed_image(live)
    point,displacements,grid=physical_grid(hand,K,E)
    offsets=np.arange(-24,25,8)
    X=[];cost=[]
    for oy in offsets:
        for ox in offsets:
            xy=np.rint(point+np.array([ox,oy])).astype(int)
            xy=np.clip(xy,4,123)
            x,y=xy
            patch=np.ascontiguousarray(src[y-3:y+4,x-3:x+4])
            c=cv2.matchTemplate(current,patch,cv2.TM_SQDIFF)/(patch.size)
            ij=xy[None]+displacements-3
            valid=((ij>=0)&(ij<np.array([c.shape[1],c.shape[0]]))).all(1)
            bounded=np.clip(ij,0,np.array([c.shape[1]-1,c.shape[0]-1]))
            values=np.maximum(c[bounded[:,1],bounded[:,0]],0)
            values=values/(.012+patch.var((0,1)).mean())
            values[~valid]=2
            values=np.minimum(values,2).astype("f")
            pixels=patch.reshape(-1,4)
            X.append(np.r_[ox/12,oy/12,(ox*ox+oy*oy)/144,pixels.mean(0),pixels.std(0),
                          np.quantile(values,[.01,.1,.5]),values[len(values)//2]])
            cost.append(values)
    return np.array(X,dtype="f"),np.array(cost,dtype="f"),grid


def predict_numpy(X,cost,grid,rule,archive):
    prior=-.5*X[:,2]
    if rule=="gaussian":
        weights=softmax(prior)
        inv_temperature=36.
    else:
        norm=(X-archive["center"])/archive["scale"]
        hidden=np.tanh(norm@archive["w1"].T+archive["b1"])
        weights=softmax(prior+hidden@archive["w2"]+archive["b2"].item())
        inv_temperature=archive["temperature"].item()
    radius=np.linalg.norm(grid[:,:2],axis=-1)
    logits=-inv_temperature*(weights@cost)-.5*(radius/.12)**2
    logits[radius>.18]=-1e4
    probabilities=softmax(logits)
    result=probabilities@grid
    return result,weights


def output(X,cost,grid,rule,archive):
    if rule=="gaussian":return predict_numpy(X,cost,grid,rule,None)
    predictions=[];weights=[]
    for seed in (11,22,33):
        prefix=f"{rule}_{seed}_"
        params={k[len(prefix):]:archive[k] for k in archive.files if k.startswith(prefix)}
        d,w=predict_numpy(X,cost,grid,rule,params)
        predictions.append(d);weights.append(w)
    return np.mean(predictions,axis=0),np.mean(weights,axis=0)
