"""Independent current-to-goal image derivative control using the same privileged source labels."""
import numpy as np
from PIL import Image


def pixels(rgb):return np.asarray(Image.fromarray(rgb).resize((96,96),Image.Resampling.BOX)).astype('f')/255


def block_mean(z,grid):
    s=z.shape[1]//grid
    return z.reshape(len(z),grid,s,grid,s,*z.shape[3:]).mean(axis=(2,4))


def flow_vector(current,goal):
    # Symmetric spatial derivatives and odd time derivatives make the estimate change sign on image swap.
    initial=np.asarray(current,'f');target=np.asarray(goal,'f');out=[]
    for stride,grid in [(1,12),(2,6)]:
        a=initial if stride==1 else block_mean(initial,48);b=target if stride==1 else block_mean(target,48)
        center=(a+b)*.5;dt=b-a;gx=np.gradient(center,axis=2);gy=np.gradient(center,axis=1)
        moving=np.abs(dt).max(-1)+.008
        def mean(k):return block_mean(k,grid)
        xx=mean(moving*(gx*gx).mean(-1))+.000015;yy=mean(moving*(gy*gy).mean(-1))+.000015
        xy=mean(moving*(gx*gy).mean(-1));tx=mean(moving*(gx*dt).mean(-1));ty=mean(moving*(gy*dt).mean(-1))
        denom=(xx*yy-xy*xy).clip(1e-12);u=(xy*ty-yy*tx)/denom;v=(xy*tx-xx*ty)/denom
        motion=mean(np.abs(dt)).mean(-1)
        features=np.concatenate([np.stack([u,v,u*np.sqrt(motion+.001),v*np.sqrt(motion+.001)],-1),mean(dt)],-1)
        out.append(features.reshape(len(a),-1))
    return np.concatenate(out,axis=1).astype('f')
