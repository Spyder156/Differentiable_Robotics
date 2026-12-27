"""Read identical expanded models through only their 32 common output coordinates per cell."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from physical_readout import Reader,physical_rows,physical_summary,event,mug_arrays
from train import sha,atomic


class CommonReader:
    def __init__(self,root,checkpoint):
        self.base=Reader(root,checkpoint);self.width=32;self.last_full=None
    def load(self,path,mug=False):
        self.last_full=self.base.load(path,mug)
        return self.last_full[...,:self.width]
    def plan(self,z):
        assert self.last_full is not None
        cmd=torch.tensor([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1],[.06,0,0,0,0,0,-1]],device='cuda')
        u=((cmd-self.base.mean)/self.base.sd)[:,None].expand(-1,4,-1).reshape(3,28)
        u=torch.cat([u,u.new_ones((3,1))],1);hist=self.last_full[0,[0,4,8,12]];h=None;state=None
        for t in range(5):state,h=self.base.net.advance(hist[t,None].expand(3,-1,-1) if t<4 else state,u if t>=3 else u[:1].expand(3,-1),h)
        cost=(state[:,None,:,:self.width]-z[None,:3,-1]).square().mean((2,3))
        return dict(cost=cost.cpu().tolist(),choices=cost.argmin(0).cpu().tolist(),shuffled=cost.roll(1,0).argmin(0).cpu().tolist())


@torch.inference_mode()
def run(root):
    out=root/'common_width';out.mkdir(exist_ok=True);cache=root/'assay_cache';files=sorted((root/'guarded/models').glob('large*.pt'))
    assert len(files)==6
    atomic(out/'protocol.json',dict(origin='Diagnostic after the native-width larger architecture yielded a relative readout improvement. Prespecified projection takes exactly the first 32 of the trained 96 per-cell coordinates, same as actor handoff. Source readout refit under these 544 coordinates, same native models, seeds, test scenes and hyperparameter menu.',weights={f.name:sha(f) for f in files},source=sha(Path(__file__))))
    for ck in files:
        reader=CommonReader(root,ck);cal=physical_rows(reader,sorted((cache/'calibration').glob('*.npz')));mu,w=event(cal)
        x,y,_,_=mug_arrays(reader,cache/'mug_train');v,vy,_,_=mug_arrays(reader,cache/'mug_validation')
        center=x.mean(0);xx=x-center;scale=np.square(xx).sum(1).mean().clip(.000001);fits=[]
        for alpha in [.001,.01,.1,1.]:
            ww=xx.T@np.linalg.solve(xx@xx.T/scale+alpha*np.eye(len(xx)),np.where(y==1,-1.,1.))/scale
            fits.append(((np.where((v-center)@ww>0,2,1)==vy).mean(),ww))
        best=int(np.argmax([rr[0] for rr in fits]));atomic(out/(ck.stem+'_freeze.json'),dict(weight=sha(ck),validation=[x[0] for x in fits],chosen_index=best))
        test=physical_rows(reader,sorted((cache/'fresh').glob('*.npz')))
        for r in test:r['class_pred']=((r.pop('vector')-mu)@w).argmax(1).tolist()
        tx,ty,tg,_=mug_arrays(reader,cache/'mug_test');pred=np.where((tx-center)@fits[best][1]>0,2,1);valid=ty>0;means=[float((pred[(tg==g)&valid]==ty[(tg==g)&valid]).mean()) for g in np.unique(tg)]
        result=dict(physical=physical_summary(test),scenes=test,identity=float((pred[valid]==ty[valid]).mean()),identity_by_layout=means)
        atomic(out/(ck.stem+'.json'),result);print(ck.stem,result['physical']['macro'][3:5],result['identity'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root)

