"""Fixed signed change-of-unit-tangent retrieval, independent of observer training and clock policy."""
import numpy as np
LANDMARKS=("ref_close","ref_lift")
WIDTHS=(4,8)
def cut_indices(ticks,center,width):
    ii=np.searchsorted(ticks,np.array([center-width,center,center+width]),side="right")-1
    return ii if ii.min()>=0 and np.unique(ii).size==3 and center+width<=ticks[-1]+1 else None

def directions(x):
    x=x.reshape(3,-1).astype(np.float32);v=np.diff(x,axis=0);n=np.linalg.norm(v,axis=1);valid=n.min()>1e-6
    tangent=v/np.maximum(n[:,None],1e-10);return tangent[1]-tangent[0],x[2]-x[0],bool(valid)
def extract(x,ticks,meta):
    result=[];chord=[];ok=[]
    for k in LANDMARKS:
        for w in WIDTHS:
            ii=cut_indices(ticks,int(meta[k]),w)
            if ii is None:
                zz=np.zeros(x[0].size,np.float16);result.append(zz);chord.append(zz);ok.append(False)
            else:
                t,d,b=directions(x[ii]);result.append(t.astype(np.float16));chord.append(d.astype(np.float16));ok.append(b)
    return dict(turn=np.stack(result),chord=np.stack(chord),valid=ok)
