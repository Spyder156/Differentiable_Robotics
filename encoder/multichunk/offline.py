"""Replay entire demonstration observation streams through independently frozen tokenizers."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from anchor import BASE,components
from multichunk import Mixer,MIN_AGE,MAX_AGE,logits
from train import read_episodes,segment_costs


def hard(scores,mode,bias,schedule):
    n,L=scores.shape;cuts=np.zeros((n,L),bool);last=np.zeros(n,int);count=np.ones(n,int);cuts[:,0]=True
    for t in range(1,L):
        age=t-last;go=(age>=MAX_AGE)|((age>=MIN_AGE)&(logits(scores[:,t],age)>=bias))
        if mode=='fixed' or schedule=='fixed10':go=age>=10
        if schedule=='quota40':
            phase=t%40;remain=4-count
            if phase==0:go=np.ones(n,bool);count.fill(0)
            else:go=(remain>0)&(age>=MIN_AGE)&(phase>=40-MAX_AGE*remain)&(go|(phase>=40-MIN_AGE*remain))
        last[go]=t;cuts[:,t]=go;count+=go
    return cuts


@torch.inference_mode()
def evaluate(model,mode,bias,episodes,pol,dec,norm):
    rows=[];rng=np.random.default_rng(13)
    for i in range(0,len(episodes),8):
        ee=episodes[i:i+8];z,q,a=[pad_sequence([e[k] for e in ee],batch_first=True) for k in ('z','q','a')];lens=[len(e['a']) for e in ee];L=max(lens)
        prev=F.pad(a[:,:-1],(0,0,1,0));v=pad_sequence([e['inertia'] for e in ee],batch_first=True) if model.inertia_dim else None
        contexts={False:model.sequence(z,q,prev,inertia=v)[0]}
        if v is not None:contexts[True]=model.sequence(z,q,prev,inertia=v,mask_inertia=True)[0]
        scores={masked:model.scores(h,mode).cpu().numpy() for masked,h in contexts.items()};allcuts={};per=[dict(episode=e['id'],task=e['task'],frames=n,arms={}) for e,n in zip(ee,lens)]
        cases=[('native',False),('fixed10',False),('quota40',False)] if mode!='fixed' else [('native',False)]
        if model.inertia_dim:cases.extend([('native',True),('quota40',True),('yoked_quota40',True)])
        for schedule,mask in cases:
            key=('masked_' if mask else '')+schedule;cuts=allcuts['quota40'] if schedule=='yoked_quota40' else hard(scores[mask],mode,bias,schedule);allcuts[key]=cuts
            costs,_=segment_costs(model,pol,dec,ee,[0]*len(ee),z,contexts[mask],a,cuts,1,norm,rng,False);vals=costs.cpu().numpy()
            for j,(record,n) in enumerate(zip(per,lens)):
                ind=np.flatnonzero(cuts[j,:n]);dur=np.diff(np.r_[ind,n]);record['arms'][key]=dict(mae=float(vals[j,:n].mean()),calls=len(ind),durations=dur.tolist())
                if model.inertia_dim and mask:
                    ref=allcuts['quota40'] if 'quota' in key else allcuts['native'];record['arms'][key]['boundary_disagreements']=int(np.count_nonzero(cuts[j,:n]!=ref[j,:n]))
                    record['mean_score_mask_difference']=float(abs(scores[False][j,:n]-scores[True][j,:n]).mean())
        rows.extend(per)
    return rows


def main(args):
    root=args.root;meta=json.loads((root/'cache/manifest.json').read_text());folder=root/('inertia_models' if args.inertia else 'models');out=root/'offline'/folder.name;out.mkdir(exist_ok=True,parents=True)
    pol,dec=components('cuda');norm={k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in dict(np.load(BASE/'norm.npz')).items()};data={s:read_episodes(root/'cache',meta['splits'][s],args.inertia,min_length=1) for s in ('validation','unseen')}
    names=[f'{mode}_s{s}' for s in (11,22,33) for mode in (('geometry','free') if args.inertia else ('fixed','geometry','free'))]
    if not args.inertia:names.insert(0,'anchor')
    for name in names:
        while not (folder/f'{name}.pt').exists():time.sleep(5)
        path=out/f'{name}.json';ck=torch.load(folder/f'{name}.pt',weights_only=True,map_location='cuda');model=Mixer(ck.get('inertia_dim',0)).cuda().eval();model.load_state_dict(ck['model'])
        rows={s:evaluate(model,ck['mode'],ck['threshold'],ee,pol,dec,norm) for s,ee in data.items()}
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(path);print('evaluated',name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--inertia',action='store_true');main(p.parse_args())
