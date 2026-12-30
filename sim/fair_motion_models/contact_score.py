"""Fit only source physical acquisition labels, selecting on the original validation partition."""
import io,json,sys
import numpy as np
import torch
from contact_extract import read_packet,write_packet


def gram(x,train):
    x=x.flatten(1).float();x=x-x[train].mean(0);scale=x[train].square().sum(1).mean().clamp_min(1e-12);return x@x[train].T/scale


def paired(rows,groups,modes,y):
    out=[]
    for g in np.unique(groups[rows]):
        ix=rows[groups[rows]==g];base=ix[modes[ix]=='nominal'];assert len(base)==1 and len(ix)==5
        for j in ix:
            i=base[0]
            if y[j]!=y[i]:out.append((i,j)if y[i]>y[j]else(j,i))
    return np.array(out,int).reshape(-1,2)


def pair_metrics(s,ii):
    d=s[ii[:,0]]-s[ii[:,1]];return dict(n=len(ii),higher=int((d>0).sum()),tied=int((d==0).sum()),score=float(np.mean((d>0)+.5*(d==0)))if len(ii)else None)


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with np.load(io.BytesIO(read_packet()))as data:d={k:data[k]for k in data.files}
    z=torch.from_numpy(d['features']).cuda().float();q=torch.from_numpy(d['q']).cuda().float();y0=d['hold'].astype('f');split=d['split'];groups=d['group'];modes=d['mode'];task=d['task_name'];tr=np.flatnonzero(split=='train');va=np.flatnonzero(split=='validation');cy=torch.from_numpy(y0[tr]).cuda();mean=cy.mean();y=cy-mean
    kernels=[]
    for modality in (z,q[:,:,-2:]):
        xs=(modality[:,-1],modality[:,2]-modality[:,1],modality[:,1]-modality[:,0]);kernels.append(sum(gram(x,tr)for x in xs)/3)
    pairs={sp:paired(np.flatnonzero(split==sp),groups,modes,y0)for sp in np.unique(split)}
    base={};preds={};coeff={}
    for name,k in [('vision',kernels[0]),('fingers',kernels[1]),('both',sum(kernels)/2)]:
        best=(-1.,-np.inf,-np.inf);chosen=None;checks=[]
        for rho in (.01,.1,1.,10.):
            c=torch.linalg.solve(k[tr]+torch.eye(len(tr),device='cuda')*rho,y);sc=(k@c+mean).cpu().numpy();pm=pair_metrics(sc,pairs['validation']);mse=float(np.mean((sc[va]-y0[va])**2));key=(pm['score'],-mse,rho)
            checks.append(dict(rho=rho,validation_pair=pm,validation_mse=mse))
            if key>best:best=key;chosen=(rho,c.cpu().numpy(),sc)
        rho,c,sc=chosen;preds[name]=sc;coeff[name]=c;base[name]=dict(penalty=rho,selection=checks,splits={})
        for sp,ii in pairs.items():
            sel=split==sp;table={str(t):pair_metrics(sc,ii[task[ii[:,0]]==t])for t in np.unique(task[sel])}
            base[name]['splits'][sp]=dict(pair=pair_metrics(sc,ii),cases=int(sel.sum()),accuracy=float(np.mean((sc[sel]>.5)==y0[sel])),positive=int(y0[sel].sum()),by_task=table)
    optical={};z=z.cpu().numpy();jit=d['jitter'];rawq=d['q']
    for sp in ['train','validation','newlayout','newtask']:
        sel=split==sp;optical[sp]={}
        for v,view in enumerate(('exterior','wrist')):
            for region,sl,num in (('cls',slice(0,1),0),('patch',slice(1,None),1)):
                physical=np.linalg.norm((z[sel,2,v,sl]-z[sel,1,v,sl]).reshape(sel.sum(),-1),axis=1);noise=jit[sel,2,v,num];move=np.linalg.norm(rawq[sel,2,:3]-rawq[sel,1,:3],axis=1)>=.005
                for nm,mask in [('all',np.ones(len(move),bool)),('eef_moves_5mm',move)]:
                    a=physical[mask];b=noise[mask];optical[sp][f'{view}_{region}_{nm}']=dict(rows=int(mask.sum()),median_four_tick_visual_delta=float(np.median(a))if len(a)else None,median_single_pixel_delta=float(np.median(b))if len(a)else None,probability_real_exceeds_shift=float(np.mean(a>b))if len(a)else None)
    write_packet('scores.json',json.dumps(dict(readout=base,jitter=optical)).encode());buf=io.BytesIO();np.savez_compressed(buf,id=d['id'],**{n+'_score':v for n,v in preds.items()},**{n+'_dual_coef':v for n,v in coeff.items()});write_packet('utility.npz',buf.getvalue())

if __name__=='__main__':main()
