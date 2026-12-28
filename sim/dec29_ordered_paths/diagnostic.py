"""Full-sensor and full-latent path-geometry assay, evaluated on actual closed-loop motion."""
from pathlib import Path
import argparse,hashlib,io,json,sys,tarfile
import numpy as np
from actor import row_pca
from visual import full
from protocol import save,sha
from capture import send,receive

METHODS=['ordered_geometry','ordered_direct','fixed_direct','geometry_swapped','geometry_zero_area','geometry_swapped_area','geometry_impulse','direct_impulse','geometry_endpoint','geometry_scrambled','hold','measured_reference']

def register(root):
    o=dict(parent=sha(root/'protocol.json'),methods=METHODS,source_projection='Compare every one of 1260 frozen regional camera channels (source scale only) with all 64 source-PCA coordinates. Evaluate the exterior product over all unordered coordinate pairs exactly via Gram identities, including all 793170 planes of the raw sensor. No PCA to two or three coordinates. Both goals share the same final prompt. Results assess recognition of realized movement after execution.',
     design='For each genuinely matched physical start, deduplicate native command sequences across learned policies, interventions and controls, excluding the exact demonstration. Classify which of the two genuine native paths is physically closer according to full-time XYZ RMSE, ignoring ambiguous <2mm margins. Compare canonical final image (always tied), unordered mean, symmetric nearest-frame set distance, aligned full trajectory distance, signed level-2 area cosine, absolute area cosine (direction erased), and mean prefix area at 12,24,36,48,64. Compare all and each path family, task-cluster intervals. Eligible physical preference uses unmodified measured states. The synthetic exact reversal check tests an algebraic identity only; the real opposite paths are the substantive test.')
    p=root/'geometry_protocol.json'
    if p.exists():assert json.loads(p.read_text())==o
    else:save(p,o)

def area_dot(A,B,end=None):
    A=A[:end] if end else A;B=B[:end] if end else B
    x=A[:-1]-A[0];y=B[:-1]-B[0];dx=np.diff(A,axis=0);dy=np.diff(B,axis=0)
    return .25*float(np.sum((x@y.T)*(dx@dy.T)-(x@dy.T)*(dx@y.T),dtype=np.float64))

def metrics(x,y,yn, xn):
    # The antisymmetric kernel is the inner product of all D(D-1)/2 signed area coordinates.
    dist=np.maximum(0,np.square(x).sum(1)[:,None]+np.square(y).sum(1)[None]-2*(x@y.T));cos=[]
    for (t,nq,nr) in zip((13,25,37,49,65),xn,yn):
        den=np.sqrt(max(0,nq)*max(0,nr));cos.append(area_dot(x,y,t)/den if den>1e-7 else 0.)
    return dict(endpoint=-float(dist[-1,-1]),mean=-float(np.square(x.mean(0)-y.mean(0)).sum()),
          set=-float(.5*(dist.min(0).mean()+dist.min(1).mean())),aligned=-float(np.diagonal(dist).mean()),signed_area=cos[-1],unsigned_area=abs(cos[-1]),prefix_area=float(np.mean(cos)))

def measure(z,w):
    real=z['goal_rgb'];anchor=real[0,0];cache={}
    def codes(ims):
        keys=[hashlib.sha256(im.tobytes()).digest()for im in ims];unknown={}
        for key,im in zip(keys,ims):
            if key not in cache:unknown[key]=im
        if unknown:
            xs=full(anchor,np.stack(list(unknown.values())))
            for k,a in zip(unknown,xs):cache[k]=a
        return np.stack([cache[k]for k in keys])
    ref=[codes(x)for x in real];ref[1][-1]=ref[0][-1];modes=z['methods'].tolist();all_rgb=z['rgb'];actions=z['actions'];Q=z['q'];G=z['goal_q'];seen=set();paths=[];coord=[]
    transforms={'raw1260':lambda x:x/w['raw_scale'],'actor64':lambda x:row_pca(x,w)}
    ri={};rnorm={}
    for k,fn in transforms.items():
        ri[k]=[fn(x).astype('f')for x in ref];rnorm[k]=[[area_dot(y,y,t)for t in (13,25,37,49,65)]for y in ri[k]]
    for o in (0,1):
        for m in METHODS:
            n=modes.index(m);key=hashlib.sha256(actions[o,n].tobytes()).digest()
            if key in seen:continue
            seen.add(key);x=codes(all_rgb[o,n]);q=Q[o,n]
            mm=[float(1000*np.sqrt(np.square(q[1:,:3]-g[1:,:3]).sum(1).mean()))for g in G]
            rr=dict(order=o,method=m,physical_rmse=mm,results={})
            for k,fn in transforms.items():
                realz=fn(x).astype('f');norm=[area_dot(realz,realz,t)for t in (13,25,37,49,65)]
                rr['results'][k]=[metrics(realz,ri[k][j],rnorm[k][j],norm)for j in (0,1)]
            paths.append(rr)
    # Exact time-reversal of a recorded sequence preserves the set of frames. Verify sign reversal independently of physical target matching.
    reversal={}
    for k,goals in ri.items():
        y=goals[0];n=area_dot(y,y);rev=area_dot(y,y[::-1]);reversal[k]=dict(norm_squared=n,cosine=float(rev/n) if n>1e-7 else None,native_opposite_cosine=metrics(y,goals[1],rnorm[k][1],rnorm[k][0])['signed_area'])
    # 3 displayed coordinates are from the original source PCA basis. All metrics above use 64 or 1260.
    show={}
    for o in (0,1):
        show[str(o)]={'reference':ri['actor64'][o][:,:3].round(4).tolist()}
        for m in modes:
            raw=codes(all_rgb[o,modes.index(m)]);show[str(o)][m]=row_pca(raw,w)[:,:3].round(4).tolist()
    return dict(record=np.array(json.dumps(dict(paths=paths,reference=reversal,unique_images=len(cache),pca3=show),separators=(',',':'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','stream','receive']);p.add_argument('root',type=Path);a=p.parse_args()
    if a.mode=='register':register(a.root)
    elif a.mode=='receive':receive(a.root)
    else:
        with np.load(a.root/'camera.npz')as w,tarfile.open(fileobj=sys.stdin.buffer,mode='r|*')as tar:
            for member in tar:
                if member.isfile() and member.name.endswith('.npz'):
                    with np.load(io.BytesIO(tar.extractfile(member).read())) as z:send(Path(member.name).stem,measure(z,w))
