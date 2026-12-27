"""Re-score frozen models after native clipping, under exactly the stated L1 criterion."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from model import CONTEXT,MAX,TICKS,Segmental,online_starts
from metric_model import MetricMotor,scales
from metric_train import SensorBank


@torch.no_grad()
def score(model,bank,stats,text,kind):
    rng=np.random.default_rng(957);results=[]
    fixed_ix=int(torch.all(model.lengths==7,dim=1).nonzero().flatten()[0])
    starts,span=model.starts.cpu().numpy(),model.lengths.cpu().numpy()+1
    mapping={tuple(row):i for i,row in enumerate(starts)}
    for i in range(0,len(bank.rows),24):
        ids=np.arange(i,min(i+24,len(bank.rows)));off=np.array([rng.integers(n-CONTEXT-TICKS+1) for n in bank.size[ids]])
        x,q,prev,lang,truth=bank.read(ids,off,stats,text)
        motor,logit,_=model.outputs(x,q,prev,lang,kind)
        issued=motor*stats['as']+stats['am'];issued[...,:6]=issued[...,:6].clamp(-1,1)
        issued[...,6]=torch.where(issued[...,6]>0,1.,-1.)
        truth=truth*stats['as']+stats['am']
        idx=torch.arange(TICKS,device='cuda')[:,None]+torch.arange(MAX,device='cuda')
        err=(issued-truth[:,idx.clamp(max=TICKS-1)]).abs()
        prefix=err.mean(-1).cumsum(-1)
        path=prefix[:,model.starts,model.lengths].sum(-1)/TICKS
        if kind=='fixed':expected=path[:,fixed_ix]
        else:expected=(model.log_prior(logit).exp()*path).sum(1)
        for j,s in enumerate(ids):
            cuts=online_starts(logit[j].sigmoid().cpu().numpy(),kind)
            c=mapping[tuple(cuts)];oracle=int(path[j].argmin())
            executed=torch.cat([issued[j,k,:l] for k,l in zip(starts[c],span[c])])
            group=(executed-truth[j]).abs().mean(0)
            results.append(dict(task=int(bank.task[s]),id=bank.rows[s]['id'],expected=float(expected[j]),median=float(path[j,c]),fixed=float(path[j,fixed_ix]),
                                oracle=float(path[j,oracle]),translation=float(group[:3].mean()),rotation=float(group[3:6].mean()),
                                gripper_mismatch=float(((executed[:,6]>0)!=(truth[j,:,6]>0)).float().mean())))
    return dict(units='Mean absolute deployed command difference against teacher-forced expert commands in simulator actuator units, after arm clipping and gripper sign threshold. Delta translation/rotation differ in physical scale. Oracle minimizes precisely this L1 within four cuts.',
                rows=results,macro={a:float(np.mean([np.mean([r[a] for r in results if r['task']==t]) for t in set(bank.task)])) for a in ('median','expected','fixed','oracle','translation','rotation','gripper_mismatch')})


def run(root,base,code,textfile):
    sys.path.insert(0,str(code));from straight_model import VisualEncoder
    valid=json.loads((base/'design.json').read_text())['splits']['unseen']
    out=root/'deployed_replay';out.mkdir(exist_ok=True)
    banks={'raw':SensorBank(base,valid,'raw'),'inertia':SensorBank(base,valid,'inertia')}
    with np.load(textfile) as f:
        w=torch.as_tensor(f['tokens'],dtype=torch.float32,device='cuda');mask=torch.as_tensor(f['mask'],device='cuda').bool()
        text=(w*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    for _ in range(600):
        for typ,folder in [('segmental',root),('metric',root/'metric'),('execution',root/'execution')]:
            for p in sorted(folder.glob('*.pt')):
                dest=out/(typ+'_'+p.stem+'.json')
                if dest.exists() or not p.with_suffix('.json').is_file():continue
                ck=torch.load(p,map_location='cuda',weights_only=True);source=ck.get('source','raw');kind=ck['kind']
                model=MetricMotor(ck['lang_dim'],scales(base/'projections.npz',source)) if typ=='metric' else Segmental(VisualEncoder(False),ck['lang_dim'])
                model.load_state_dict(ck['weights']);model.cuda().eval()
                data=score(model,banks[source],ck['stats'],text,kind);tmp=dest.with_suffix('.part')
                tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(dest)
        if len(list(out.glob('*.json')))==45:
            (out/'complete').write_text('45 frozen fits re-scored in native units\n');return
        time.sleep(30)
    raise RuntimeError('Incomplete physical command audit')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','base','code','text'):p.add_argument(n,type=Path)
    a=p.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('high');run(a.root,a.base,a.code,a.text)
