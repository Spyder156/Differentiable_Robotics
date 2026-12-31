"""Conservative source-return selection for fixed8 six-query correction windows."""
from pathlib import Path
import hashlib,json
import numpy as np

class Gate:
    def clean(self,x):
        x=((np.atleast_2d(x)-self.mu)/self.sd).clip(-5,5)
        groups=[(0,64),(64,79),(79,149)]+([(149,219)] if self.full else [])
        return np.concatenate([x[:,a:b]/np.sqrt((b-a)*len(groups)) for a,b in groups],axis=1)
    @staticmethod
    def kernel(a,b):
        dist=np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T,0)
        return .5*(a@b.T)+.5*np.exp(-.5*dist)+1
    def values(self,x):
        return self.kernel(self.clean(x),self.x)@self.dual
    def decide(self,x):
        v=self.values(x)[0];k=int(np.argmax(v))
        return [0.5,1.][k] if v[k]>self.threshold else 0.
    def fit(self,rows,full):
        self.full=full
        x=np.array([r['x'] for r in rows]);goals=np.array([r['y'] for r in rows])
        self.mu=x.mean(0);self.sd=x.std(0).clip(.05,None);self.x=self.clean(x)
        self.dual=np.linalg.solve(self.kernel(self.x,self.x)+2*np.eye(len(x)),goals[:,1:]-goals[:,:1])
    @classmethod
    def load(cls,folder,kind):
        obj=cls()
        with np.load(folder/f'{kind}.npz') as d:
            for key in ('mu','sd','x','dual'):setattr(obj,key,d[key])
            obj.full=bool(d['full']);obj.threshold=float(d['threshold'])
        return obj
def read_cases(folder,split):
    enrolled=[]
    for path in sorted((folder/split).glob('*/**/*_0.npz')):
        group=[];prefix=path.name[:-len('0.npz')]
        for arm in ('0','0.5','1'):
            f=path.with_name(prefix+arm+'.npz')
            with np.load(f) as z:
                group.append(dict(x=z['features'].astype('d'),y=int(z['goal']),reached=bool(z['reached']),seed=int(z['seed']),
                                  case=json.loads(str(z['case'])),key=(tuple(z['initial']),str(z['decision_fingerprint']),str(z['prefix_sha']),str(z['command_sha']))))
        r=group[0];r['valid']=all(g['key']==r['key'] and g['reached']==r['reached'] and np.array_equal(g['x'],r['x']) for g in group)
        r['y']=[g['y'] for g in group];enrolled.append(r)
    return enrolled
def main(folder):
    tr=read_cases(folder,'fit');val=read_cases(folder,'validation')
    assert len(tr)==108 and len(val)==54,(len(tr),len(val))
    train=[r for r in tr if r['valid'] and r['reached']]
    vv=[r for r in val if r['valid']]
    def info(rr):
        return dict(enrolled=len(rr),strict=sum(r['valid'] for r in rr),eligible=sum(r['valid'] and r['reached'] for r in rr),
                    differing=sum(r['valid'] and len(set(r['y']))>1 for r in rr))
    receipt=dict(source=info(tr),validation=info(val),heads={})
    for m in ('context','plan'):
        g=Gate();g.fit(train,m=='plan');grid=[]
        for th in (0.,.05,.15,.30,1e9):
            g.threshold=th;chosen=[g.decide(r['x']) if r['reached'] else 0. for r in vv]
            achieved=sum(r['y'][int(2*a)] for r,a in zip(vv,chosen))
            grid.append(dict(threshold=th,goals=achieved,corrected=sum(a>0 for a in chosen)))
        win=max(grid,key=lambda r:(r['goals'],-r['corrected'],r['threshold']));g.threshold=win['threshold']
        path=folder/f'{m}.npz';np.savez(path,mu=g.mu,sd=g.sd,x=g.x,dual=g.dual,full=g.full,threshold=g.threshold)
        receipt['heads'][m]=dict(selected=win,grid=grid,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder/'weights_lock.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
