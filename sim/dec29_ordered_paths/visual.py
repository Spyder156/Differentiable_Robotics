"""Full regional exterior-camera changes, with no object identifiers or reference robot coordinates."""
import numpy as np

def pool(x,grid):
    stride=x.shape[1]//grid
    return x.reshape(len(x),grid,stride,grid,stride,3).mean((2,4))

def means(x,grid):
    stride=x.shape[1]//grid
    return x.reshape(len(x),grid,stride,grid,stride,*x.shape[3:]).mean((2,4))

def raw(anchor,images):
    current=np.atleast_3d(anchor).astype('f')/255
    images=np.asarray(images,'f')/255
    if images.ndim==3:images=images[None]
    a=np.broadcast_to(current,images.shape);b=images;out=[]
    for width,grid in [(96,12),(48,6)]:
        if width==48:a=pool(a,48);b=pool(b,48)
        center=(a+b)*.5;dt=b-a;gx=np.gradient(center,axis=2);gy=np.gradient(center,axis=1);moving=np.abs(dt).max(-1)+.008
        avg=lambda x:means(x,grid)
        xx=avg(moving*(gx*gx).mean(-1))+.000015;yy=avg(moving*(gy*gy).mean(-1))+.000015;xy=avg(moving*(gx*gy).mean(-1));tx=avg(moving*(gx*dt).mean(-1));ty=avg(moving*(gy*dt).mean(-1));den=np.maximum(xx*yy-xy*xy,1e-12)
        u=(xy*ty-yy*tx)/den;v=(xy*tx-xx*ty)/den;motion=np.sqrt(avg(abs(dt)).mean(-1)+.001)
        out.append(np.concatenate([np.stack([u,v,motion*u,motion*v],-1),avg(dt)],-1).reshape(len(images),-1))
    return np.concatenate(out,axis=1).astype('f')

def full(anchor,images):
    return np.concatenate([raw(anchor,images[i:i+8])for i in range(0,len(images),8)])
