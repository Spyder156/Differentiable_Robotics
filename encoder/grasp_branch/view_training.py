"""Train a view-consistent visual adapter and downstream geometric policy on paired native outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import make_batch, read_manifest
from grasp_branch_features import BranchFeatures
from grasp_camera_jitter import shift
from policy import BranchPolicy, objective
from twin_gate import calibration,choose


def batch_views(root,split,enc,checkpoints):
    rows=read_manifest(root/(split+'.jsonl'));paths=sorted({r['path'] for r in rows})
    seeds={'train':[3601,3607],'validation':[],'test':[43,71]}[split]
    prepared={src:{} for src in checkpoints}
    for seed in [0,*seeds]:
        data={src:{} for src in checkpoints}
        for path in paths:
            with np.load(root/path) as z:q=z['proprio'];a=z['prev_action'];frames=z['rgb']
            if seed:
                n=int.from_bytes(hashlib.sha256((path+str(seed)).encode()).digest()[:4],'big')
                features=enc(shift(frames,3,n))
            else:
                with np.load(root/'features'/Path(path).name) as f:features={src:f[src] for src in checkpoints}
            for src,ck in checkpoints.items():
                # Preproject each physical path once to avoid retaining the full spatial token grid.
                v=torch.from_numpy(features[src].astype('float32')).cuda()
                tr=ck['transform']
                projected=((v-tr['vmean'])@tr['basis']/tr['vsd']).clamp(-8,8)
                data[src][path]=(projected,q,a)
        for src,ck in checkpoints.items():
            tr=ck['transform'];goals=ck['meta']['goals']
            # The robot and supervision channels are identical across corresponding views.
            demo=[data[src][r['path']] for r in rows]
            robot=[(np.empty((len(q),0),np.float32),q,a) for _,q,a in demo]
            inp=make_batch(robot,tr,[goals.index(r['instruction']) for r in rows])
            inp['vision']=torch.stack([v for v,_,_ in demo])
            prepared[src][seed]=inp
        print(split,seed,'encoded',flush=True)
    return rows,prepared


class ViewPolicy(nn.Module):
    def __init__(self,ck,seed_index):
        super().__init__()
        self.policy=BranchPolicy(**ck['meta']['config'])
        self.policy.load_state_dict(ck['models'][seed_index])
        d=ck['meta']['config']['vision_dim']
        self.adapter=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)

    def adapt(self,inputs):
        return {**inputs,'vision':inputs['vision']+self.adapter(inputs['vision'])}


def fit(ck,rows,batches,paired):
    payoff=torch.tensor([[r['continue_success'],r['replan_success']] for r in rows],device='cuda').float()
    ensemble=[]
    for index,seed in enumerate((11,22,33)):
        torch.manual_seed(seed)
        model=ViewPolicy(ck,index).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.001)
        rng=np.random.default_rng(seed)
        for step in range(160):
            idx=rng.choice(len(rows),32,replace=False)
            noisy=(3601,3607)[step%2] if paired else 0
            mini=lambda view:{k:v[idx] for k,v in batches[view].items()}
            clean=mini(0);adapted=model.adapt(mini(noisy))
            # Preserve the clean embedding and its temporal differences while assigning native outcome credit.
            target=clean['vision'].detach()
            loss=(objective(model.policy,adapted,payoff[idx])+.20*F.smooth_l1_loss(adapted['vision'],target)
                  +.10*F.smooth_l1_loss(adapted['vision'].diff(dim=1),target.diff(dim=1)))
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        ensemble.append(model.eval())
    return ensemble


@torch.inference_mode()
def scores(models,ids,batch):
    score=torch.stack([m.policy(**m.adapt(batch))[0] for m in models]).mean(0).tolist()
    return [dict(id=s,score=v) for s,v in zip(ids,score)]


def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    ck={s:torch.load(root/'models'/(s+'_geometry_both.pt'),map_location='cuda',weights_only=True) for s in ('raw','inertia')}
    enc=BranchFeatures()
    train,tr=batch_views(root,'train',enc,ck);val,va=batch_views(root,'validation',enc,ck)
    vids=[r['id'] for r in val];ready=[]
    for src in ck:
        for name in ['base','clean','paired']:
            if name=='base':
                models=[ViewPolicy(ck[src],i).cuda().eval() for i in range(3)]
            else:
                models=fit(ck[src],train,tr[src],name=='paired')
            cut=calibration(scores(models,vids,va[src][0]),.5)
            torch.save(dict(models=[m.state_dict() for m in models],threshold=cut,source=src,training=name),out/(src+'_'+name+'.pt'))
            ready.append((src,name,models,cut))
    # Prospective model freeze for new jitter realizations, before test-camera or target access.
    sealed={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.pt'))}
    (out/'lock.json').write_text(json.dumps(dict(test_noise_seeds=[43,71],checkpoints=sealed)))
    test,te=batch_views(root,'test',enc,ck)
    ids=[r['id'] for r in test];result=[]
    for src,name,models,cut in ready:
        clean=None
        for seed,batch in te[src].items():
            decision=choose(scores(models,ids,batch),cut)
            bits=[r['replan'] for r in decision]
            if clean is None:clean=bits
            good=[]
            for uid,bit in zip(ids,bits):
                prefix,color=uid.rsplit('_',1);j=('white','red').index(color)
                y=json.loads((root/'visual'/(prefix+'.json')).read_text())['success']
                good.append(int(y[j+1 if bit else 0][j]))
            result.append(dict(source=src,training=name,noise_seed=seed,placed=sum(good),calls=sum(bits),
                               flips=sum(a!=b for a,b in zip(clean,bits))))
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print('finished',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.root,a.out)
