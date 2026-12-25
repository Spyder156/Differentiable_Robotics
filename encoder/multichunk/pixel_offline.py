"""Full task-held-out action and geometry comparison for the sealed pixel continuation."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from anchor import BASE,components
from grasp_state import Features
from multichunk import Mixer
from offline import hard
from pixel_train import Tail,VISION,normalized
from representation import measures
from train import read_episodes,segment_costs
from summary import difference,model_summary


@torch.inference_mode()
def run(base):
    torch.cuda.set_per_process_memory_fraction(.10);root=BASE.parent.parent;folder=base/'pixel_models';meta=json.loads((base/'cache/manifest.json').read_text());rows=meta['splits']['unseen'];data=read_episodes(base/'cache',rows,False,min_length=1)
    index={r['ep']:r['start'] for r in json.loads((root/'frames224/index.json').read_text())};images=np.load(root/'frames224/all_img.npy',mmap_mode='r');norm={k:torch.tensor(v,device='cuda') for k,v in dict(np.load(BASE/'norm.npz')).items()}
    vision=Features(VISION).cuda().eval();adapted=copy.deepcopy(Tail(vision)).eval();heads={};bias={}
    for name in ('adapted','frozen'):
        ck=torch.load(folder/f'geometry_{name}_s11.pt',map_location='cuda',weights_only=True);m=Mixer(2304).cuda().eval();m.load_state_dict(ck['model']);heads[name]=m;bias[name]=ck['threshold']
        if name=='adapted':
            destination=adapted.selected()
            if set(destination)!=set(ck['vision']):raise ValueError('Vision checkpoint/header mismatch')
            for k,w in ck['vision'].items():destination[k].copy_(w)
    pol,dec=components('cuda');records={'adapted':[],'frozen':[]};rng=np.random.default_rng(5014);stash=[]
    hook=vision.backbone.encoder.layer[-1].register_forward_pre_hook(lambda m,args:stash.append(args[0]))
    try:
        for s in range(0,len(data),5):
            batch=data[s:s+5];z,q,a=[pad_sequence([e[k] for e in batch],batch_first=True) for k in ('z','q','a')];vv={'adapted':[],'frozen':[]}
            for e in batch:
                i=index[e['id']];n=len(e['z']);values={'adapted':[],'frozen':[]}
                for t in range(0,n,8):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        values['frozen'].append(vision(normalized(images[i+t:i+min(t+8,n)])).float());values['adapted'].append(adapted(stash.pop()))
                for name in vv:vv[name].append(torch.cat(values[name]))
            for name,xx in vv.items():
                model=heads[name];h,_=model.sequence(z,q,F.pad(a[:,:-1],(0,0,1,0)),inertia=pad_sequence(xx,batch_first=True));scores=model.scores(h,'geometry').cpu().numpy()
                rr=[dict(task=e['task'],episode=e['id'],frames=len(e['a']),geometry=measures(v.cpu().numpy()),arms={}) for e,v in zip(batch,xx)]
                for schedule in ('native','quota40','fixed10'):
                    cuts=hard(scores,'geometry',bias[name],schedule);cost,_=segment_costs(model,pol,dec,batch,[0]*len(batch),z,h,a,cuts,1,norm,rng,False);cost=cost.cpu().numpy()
                    for i,r in enumerate(rr):
                        n=r['frames'];launch=np.flatnonzero(cuts[i,:n]);r['arms'][schedule]=dict(mae=float(cost[i,:n].mean()),calls=len(launch),durations=np.diff(np.r_[launch,n]).tolist())
                records[name].extend(rr)
            if s%50==0:print('pixel-heldout',s+len(batch),len(data),flush=True)
    finally:hook.remove()
    report={'selection':'all task-held-out demonstrations from the sealed manifest','records':records};summary={}
    for name,rr in records.items():
        summary[name]={sch:model_summary([rr],sch) for sch in ('native','quota40','fixed10')}
        summary[name]['geometry']={key:float(np.median([r['geometry'][key] for r in rr])) for key in ('median_full_dim_turn_deg','top3_variance','participation_ratio')}
    report['summary']=summary;report['adapted_minus_frozen']={s:difference(summary['adapted'][s],summary['frozen'][s]) for s in ('native','quota40','fixed10')}
    path=folder/'heldout_demonstrations.json';tmp=path.with_suffix('.part');tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(path);print(report['adapted_minus_frozen'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);run(p.parse_args().base)
