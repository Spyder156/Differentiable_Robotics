"""Source-calibrated seven-way native planning under a crossed precision intervention."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from train import atomic,sha


MODES=('native32','nativebf','headbf','backbonebf','storagebf','storage16','white32','whitebf','dino32','dinobf')
KS=(1,4,16,64,240)
ALPHAS=(.01,.1,1.)


def load_rows(root,mode,rows,fresh=False):
    h=[];g=[]
    for r in rows:
        with np.load(root/'precision_physical/features'/(r['key']+'.npz')) as d:z=d[mode]
        h.append(z[3]);ends=z[4:].reshape(7,-1,z.shape[-1])
        if fresh:ends=ends[:,[3,7]]
        assert ends.shape[1]==2
        g.append(ends)
    tensor=lambda vals:torch.from_numpy(np.stack(vals)).cuda().float()
    return tensor(h),tensor(g)


class EffectReader:
    def __init__(self,h,g):
        self.h=h;self.g=g;self.mu=h.mean(0);self.sd=h.std(0).clamp_min(.001)
        self.hnorm=(h-self.mu)/self.sd;self.effects=g-h[:,None,None]
        self.inverse=[]
        labels=torch.eye(7,device='cuda').repeat(len(h),1)-1/7
        for t in range(2):
            d=self.effects[:,:,t].flatten(0,1);center=d.mean(0);x=d-center;scale=x.square().sum(1).mean().clamp_min(1e-12)
            kernel=x@x.T/scale;eye=torch.eye(len(d),device='cuda')
            weights=[x.T@torch.linalg.solve(kernel+alpha*eye,labels)/scale for alpha in ALPHAS]
            self.inverse.append((center,weights))
    def forward(self,h,g,k):
        distance=torch.cdist((h-self.mu)/self.sd,self.hnorm)
        neigh=distance.argsort(dim=1,stable=True)[:,:k]
        mean=self.effects[neigh].mean(1)
        return torch.stack([torch.cdist(h[:,None]+mean[:,:,t],g[:,:,t]) for t in range(2)],1)
    def invert(self,h,g,i):
        costs=[]
        for t,(center,weights) in enumerate(self.inverse):
            score=(g[:,:,t]-h[:,None]-center)@weights[i]
            costs.append(-score.transpose(1,2))
        return torch.stack(costs,1)


def choose_source(reader,h,g):
    truth=torch.arange(7,device='cuda');scores={}
    for name,options,method in [('forward',KS,reader.forward),('inverse',range(len(ALPHAS)),reader.invert)]:
        allscores=[(method(h,g,k).argmin(2)==truth).float().mean((0,2)).cpu().tolist() for k in options]
        # One choice per physical time horizon on the original source validation set.
        best=np.asarray(allscores).argmax(0)
        scores[name]=dict(options=list(options),val=allscores,selected=[options[int(i)] for i in best])
    return scores


def format_choice(costs):
    # [N, horizon, offered command, requested image]
    chosen=costs.argmin(2);rank=costs.argsort(dim=2,stable=True).argsort(dim=2).diagonal(dim1=2,dim2=3)+1
    return chosen.cpu().tolist(),rank.cpu().tolist()


def crossed(src):
    if src in ('native32','nativebf'):return ('native32','nativebf')
    if src in ('white32','whitebf'):return ('white32','whitebf')
    if src in ('dino32','dinobf'):return ('dino32','dinobf')
    return (src,)


def study(root):
    d=root/'precision_physical';source=json.loads((root/'counterfactual/protocol.json').read_text())['rows'];tr=[r for r in source if r['split']=='train'];va=[r for r in source if r['split']=='validation'];test=json.loads((d/'protocol.json').read_text())['rows']
    assert (len(tr),len(va),len(test))==(240,60,40)
    while not (d/'features_source.json').exists():time.sleep(10)
    src_lock=sha(d/'features_source.json');fitted={};readers={}
    for name in MODES:
        h,g=load_rows(root,name,tr);reader=EffectReader(h,g);vh,vg=load_rows(root,name,va)
        settings=choose_source(reader,vh,vg);fitted[name]=settings
        # Save derivative-free source readers and immutable context sufficient to reconstruct scores.
        small={}
        for t,(_,weights) in enumerate(reader.inverse):
            small['center_'+str(t)]=reader.inverse[t][0].cpu().numpy()
            small['weight_'+str(t)]=weights[settings['inverse']['selected'][t]].cpu().numpy()
        model_dir=d/'models';model_dir.mkdir(exist_ok=True)
        path=model_dir/(name+'.npz')
        with path.with_suffix('.part').open('wb') as f:np.savez(f,**small)
        path.with_suffix('.part').replace(path);settings['weights']=sha(path)
        readers[name]=reader
    freeze=d/'fit_lock.json';atomic(freeze,dict(code=sha(Path(__file__)),precision_code=src_lock,
       cohort=sha(d/'protocol.json'),source_vectors=src_lock,training=[r['key'] for r in tr],
       calibration=[r['key'] for r in va],fits=fitted,alphas=ALPHAS))
    print('Source-only readers frozen',sha(freeze),flush=True)
    while not (d/'features_fresh.json').exists():time.sleep(10)
    predictions={}
    for name,reader in readers.items():
        for run_as in crossed(name):
            h,g=load_rows(root,run_as,test,True);pair=name+'__'+run_as
            out={}
            for key,method in [('forward',reader.forward),('inverse',reader.invert)]:
                pars=fitted[name][key]['selected']
                cost=torch.stack([method(h,g,k)[:,t] for t,k in enumerate(pars)],1)
                picked,ranks=format_choice(cost);out[key]={'choices':picked,'ranks':ranks}
            predictions[pair]=out
    sealed=d/'choices.json';atomic(sealed,dict(fit=sha(freeze),features=sha(d/'features_fresh.json'),order=[r['key'] for r in test],pairs=predictions))
    print('Sealed decisions',sha(sealed),flush=True)
    native=[]
    for r in test:
        with np.load(d/'scenes'/(r['key']+'.npz')) as f:
            native.append(f['q'][:,[3,7]])
    q=np.stack(native);allrows={}
    for pair,v in predictions.items():
        allrows[pair]={}
        for method,r in v.items():
            sel=np.array(r['choices']);rank=np.array(r['ranks']);items=[]
            for j,case in enumerate(test):
                stages=[]
                for t in range(2):
                    truth=np.arange(7);picked=sel[j,t];state=q[j,:,t];dist=np.linalg.norm(1000*(state[picked,:3]-state[:,:3]),axis=1);jaw=(state[:,6]-state[:,7])*1000;err=np.abs(jaw[picked]-jaw)
                    stages.append([float((picked==truth).mean()),float(rank[j,t].mean()),float(dist.mean()),float(err.mean()),float(((dist<=3)&(err<=5)).mean())])
                items.append(dict(key=case['key'],suite=case['suite'],task=case['task'],results=stages))
            allrows[pair][method]=items
    atomic(d/'native_results.json',dict(choices=sha(sealed),metrics=['exact native action','mean goal rank','achieved EE error mm','jaw error mm','within 3/5 mm'],physical_times=[4,8],paired=allrows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with torch.inference_mode():study(a.root)

