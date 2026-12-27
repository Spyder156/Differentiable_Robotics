"""A paired same-budget intervention on the measured intermediate image."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from pixel_camera import PixelCamera
from straight_model import World
from train import atomic,sha


@torch.inference_mode()
def plan(net,norm,start,prev,cmd,targets,midpoint):
    observed=net.encoder(start);goals=net.encoder(targets);actual=net.encoder(midpoint)
    m,sd=norm
    def pack(x):
        v=((x-m)/sd).reshape(len(x),28);return torch.cat([v,v.new_ones((len(v),1))],1)
    old=pack(prev.reshape(3,4,7));actions=pack(cmd[:,None].expand(-1,4,-1));h=None
    for t in range(3):_,h=net.advance(observed[t:t+1],old[t:t+1],h)
    ids=torch.cartesian_prod(torch.arange(7,device=observed.device),torch.arange(7,device=observed.device))
    x,h=net.advance(observed[-1:].expand(49,-1,-1),actions[ids[:,0]],h.reshape(1,17,-1).expand(49,-1,-1).reshape(49*17,-1).contiguous())
    def successors(mids):
        y,_=net.advance(mids,actions[ids[:,1]],h)
        return (y[:,None]-goals[None]).square().mean((2,3)).reshape(7,7,49)
    initial=successors(x);first=initial.reshape(49,49).argmin(0)//7;original=initial.reshape(49,49).argmin(0)
    g=torch.arange(49,device=x.device)
    # We batch all seven possible first moves for efficiency; per queried goal only
    # its already chosen first action is eligible for either seven-element suffix menu.
    blind=successors(x)[first,:,g].argmin(1)+first*7;real=successors(actual[ids[:,0]])[first,:,g].argmin(1)+first*7
    assert torch.equal(original,blind) and torch.equal(blind//7,real//7)
    return original.cpu().numpy(),real.cpu().numpy()


def stats(sel,refs,raw,images,q):
    n=len(refs);p=sel[refs];truth=refs
    e=np.linalg.norm(1000*(q[p,:3]-q[truth,:3]),axis=1);jaw=1000*(q[:,6]-q[:,7]);j=abs(jaw[p]-jaw[truth])
    camera=np.mean(np.abs(images[p].astype('float32')-images[truth].astype('float32')),axis=(1,2,3))
    feature=np.mean((raw[p]-raw[truth])**2,axis=(1,2))
    return [float((p==truth).mean()),float(e.mean()),float(j.mean()),float(((e<=3)&(j<=5)).mean()),float(camera.mean()),float(feature.mean())]


def run(root):
    comp=root/'composition';fdir=root/'feedback';train=root/'counterfactual';models=json.loads((train/'models_frozen.json').read_text());provenance=json.loads((comp/'results.json').read_text())['results'];spec=json.loads((comp/'protocol.json').read_text())['items']
    px=PixelCamera(root/'dino',root/'data/projections.npz').cuda().eval();cases=[];inputs={}
    for r in spec:
        fp=fdir/'scenes'/(r['key']+'.npz');cp=comp/'scenes'/(r['key']+'.npz');inputs[r['key']]=dict(mid=sha(fp),ends=sha(cp))
        with np.load(cp) as f,np.load(fp) as mids:
            assert len(mids['verified_endpoints'])==14 and len(set(mids['verified_endpoints']))==14
            images=f['endpoints'];rgb=np.concatenate([f['history'],images])
            with torch.inference_mode():z=torch.cat([px.cells(px.prefix(k)) for k in list(np.array_split(rgb,3))+[mids['rgb']]])
            cases.append((r,z[:4],torch.tensor(f['history_actions'],device='cuda'),torch.tensor(f['actions'],device='cuda'),z[4:53],z[53:],images,f['state']))
    atomic(fdir/'score_lock.json',dict(models=models,protocol=sha(fdir/'protocol.json'),inputs=inputs,source=sha(Path(__file__))))
    result={}
    for name,digest in models.items():
        ck=torch.load(train/'models'/(name+'.pt'),weights_only=True,map_location='cuda');net=World().cuda().eval();net.load_state_dict(ck['world']);out=[]
        for r,h,a,c,g,mid,imgs,q in cases:
            old,new=plan(net,ck['action_norm'],h,a,c,g,mid)
            existing=next(row['choices'] for row in provenance[name] if row['key']==r['key'])
            assert np.array_equal(old,existing),(name,r['key'])
            refs=np.flatnonzero(np.arange(49)//7!=np.arange(49)%7);raw=g.cpu().numpy()
            out.append(dict(key=r['key'],task=r['task'],open=stats(old,refs,raw,imgs,q),reobserve=stats(new,refs,raw,imgs,q),old=old.tolist(),new=new.tolist(),changed=int((old[refs]!=new[refs]).sum())))
        result[name]=out;print(name,np.mean([r['reobserve'] for r in out],0),flush=True)
    atomic(fdir/'results.json',dict(columns=['exact sequence accuracy','EE error mm','jaw error mm','within tolerance','camera MAE of 255','common raw DINO PC MSE'],freeze=sha(fdir/'score_lock.json'),results=result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root)

