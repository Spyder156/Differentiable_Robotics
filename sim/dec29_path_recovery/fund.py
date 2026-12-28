"""Source-calibrated causal funding allocation with exact, shared intervention spend."""
import hashlib,numpy as np
def threshold(cal):
    # At most one action per episode. Select the source median of the peak for the 50% budget.
    return float(np.median(np.max(cal,axis=1)))

def funded(ids,scores,th,block=8):
    order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(('dec29-funded/'+str(ids[i])).encode()).digest())
    choices=np.zeros(len(ids),dtype=int);guard=np.zeros(len(ids),dtype=int)
    for at in range(0,len(order),block):
        seq=order[at:at+block];assert len(seq)%2==0
        tokens=len(seq)//2
        for j,i in enumerate(seq):
            if not tokens:continue
            forced=(len(seq)-j)==tokens
            for stage,s in enumerate(scores[i]):
                if s>=th or (forced and stage==3):
                    choices[i]=stage+1;tokens-=1;guard[i]=int(forced and s<th);break
        assert tokens==0
    return choices,guard

def fixed(ids):
    order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(('dec29-funded/'+str(ids[i])).encode()).digest())
    out=np.zeros(len(ids),int);out[order[::2]]=3
    return out

