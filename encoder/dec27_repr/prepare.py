"""Project each visual cell independently, fitting PCA on source demonstrations."""
from pathlib import Path
import hashlib,json
import numpy as np
from threadpoolctl import threadpool_limits

BASE=Path('/workspace/aktok')
ROOT=Path('/dev/shm/dec27_repr')


def unpack(row):
    path=row['file']
    with np.load(BASE/'frozen_feats'/path) as d,np.load(BASE/'encoder_v1c/features_all'/path) as f:
        a=d['actions'];q=d['state'];i=f['trained']
        assert np.array_equal(a,f['actions']) and np.array_equal(q,f['state'])
        return (d['cls'],d['grid'],i[:,:256],i[:,256:].reshape(len(i),16,128)),q,a


def run():
    m=BASE/'multichunk/cache/manifest.json'
    splits=json.loads(m.read_text())['splits'];ROOT.mkdir(exist_ok=True);(ROOT/'episodes').mkdir(exist_ok=True)
    design=dict(splits=splits,split_hash=hashlib.sha256(m.read_bytes()).hexdigest(),seeds=[11,22,33],clock=10,
        dimensions=[32,128],h=96,input='17 source-PCA cells with 32 coordinates each; text + measured state + previous command',test='Fixed-clock closed-loop readout on expert observation histories; native placement scored separately.')
    (ROOT/'design.json').write_text(json.dumps(design))
    p=ROOT/'projections.npz'
    if not p.exists():
        acc=[None]*4
        for j,r in enumerate(splits['train']):
            if j%4:continue
            x,_,_=unpack(r)
            for k,matrix in enumerate(x):
                samples=matrix[::24].reshape(-1,matrix.shape[-1]).astype('float64')
                if acc[k] is None:acc[k]=[samples.sum(0),samples.T@samples,len(samples)]
                else:acc[k][0]+=samples.sum(0);acc[k][1]+=samples.T@samples;acc[k][2]+=len(samples)
        out={}
        for k,(total,gram,n) in enumerate(acc):
            mu=total/n;cov=gram/n-np.outer(mu,mu);values,vec=np.linalg.eigh(cov)
            out['mu'+str(k)]=mu.astype('float32');out['basis'+str(k)]=(vec[:,-32:][:,::-1]/np.sqrt(values[-32:][::-1].clip(.001))).astype('float32')
        np.savez(p,**out)
    with np.load(p) as f:proj=dict(f)
    for part,rows in splits.items():
        for r in rows:
            dest=ROOT/'episodes'/r['file']
            if dest.exists():continue
            x,q,a=unpack(r);cells=[]
            for k,v in enumerate(x):
                v=(v.astype('float32')-proj['mu'+str(k)])@proj['basis'+str(k)];cells.append(v.reshape(len(q),-1,32).astype('float16'))
            tmp=dest.with_suffix('.part')
            with tmp.open('wb') as w:np.savez(w,raw=np.concatenate(cells[:2],1),inertia=np.concatenate(cells[2:],1),q=q.astype('float32'),a=a.astype('float32'))
            tmp.rename(dest)
        print('prepared',part,len(rows),flush=True)
    (ROOT/'prepare.complete').write_text('ok')

if __name__=='__main__':
    with threadpool_limits(limits=3):run()

