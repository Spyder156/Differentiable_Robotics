"""Cross native and whitened goal distances on identical physical plans and exact weights."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from assay_features import Cameras
from counterfactual_fit import encode
from metric_runtime import inverse_whitening
from straight_model import World
from train import atomic,sha


def three(root):
    rows=[]
    for p in sorted((root/'assay_cache/fresh').glob('*.npz')):
        with np.load(p) as f:
            row=dict(key=p.stem,task='_'.join(p.stem.split('_')[1:3]),a=np.array([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1],[.06,0,0,0,0,0,-1]],np.float32))
            row['prev']=np.repeat(row['a'][0,None],12,0)
            row['q']=np.stack([f[s+'_q'][-1] for s in ('hold','close','translate')])
            for view in ['raw','inertia']:
                x=f[view];row[view+'_hist']=x[[0,4,8,12]]
                row[view+'_future']=x[13:].reshape(7,8,17,32)[:3][:,[3,7]]
        rows.append(row)
    assert len(rows)==16;return rows


def seven(root):
    folder=root/'counterfactual';spec=json.loads((folder/'protocol.json').read_text())
    rows=[];camera=Cameras(root)
    for r in spec['rows']:
        if r['split']!='novel':continue
        path=folder/'scenes'/(r['key']+'.npz')
        with np.load(path) as f:
            hist=f['history'];future=f['rgb'];imgs=np.concatenate([hist,future.reshape(-1,224,224,3)])
            _,raw,inertia=camera.convert(imgs)
            row=dict(key=r['key'],task=str(r['task']),a=f['actions'],prev=f['history_actions'],q=f['q'][:,-1])
            for name,x in [('raw',raw),('inertia',inertia)]:
                row[name+'_hist']=x[:4];row[name+'_future']=x[4:].reshape(7,2,17,32)
        rows.append(row)
    assert len(rows)==30;return rows


@torch.inference_mode()
def evaluate(root,ck,rows,source,train_coordinates):
    net=World().cuda().eval();net.encoder=torch.nn.Identity();net.load_state_dict(ck['world'])
    def stack(k):return torch.tensor(np.stack([r[k] for r in rows]),device='cuda').float()
    h=stack(source+'_hist');f=stack(source+'_future');scales=inverse_whitening(root/'data/projections.npz',source,'cuda')
    history=h*scales if train_coordinates=='native' else h;future=f*scales if train_coordinates=='native' else f
    _,goals,pred=encode(net,history,future,stack('prev'),stack('a'),ck['action_norm']);pred=pred[:,:,-1];target=goals[:,:,-1]
    if train_coordinates=='native':pred=pred/scales;target=target/scales
    results={}
    for label,g in [('white',1.),('native',scales)]:
        dist=((pred[:,:,None]-target[:,None,:])*g).square().mean((-1,-2));selected=dist.argmin(1).cpu().numpy();out=[]
        for i,r in enumerate(rows):
            choice=selected[i];truth=np.arange(len(choice));q=r['q'];xyz=1000*q[:,:3];jaw=1000*(q[:,6]-q[:,7]);e=np.linalg.norm(xyz[choice]-xyz,axis=1);j=abs(jaw[choice]-jaw)
            out.append(dict(key=r['key'],task=r['task'],choices=choice.tolist(),correct=float((choice==truth).mean()),eef_mm=float(e.mean()),jaw_mm=float(j.mean()),within=float(((e<=3)&(j<=5)).mean())))
        results[label]=out
    return results


def run(root):
    base=root/'coordinate_world';folder=base/'models';out={}
    while len(list(folder.glob('*.json')))<12:time.sleep(20)
    for source in ['raw','inertia']:
        for seed in [11,22,33]:
            for train in ['white','weighted','native']:
                p=(root/'fixed_world/models'/f'{source}_{seed}.pt') if train=='white' else folder/f'{source}_{train}_{seed}.pt'
                out[f'{source}_{train}_{seed}']=dict(path=str(p),hash=sha(p),source=source,train=train)
    atomic(base/'score_lock.json',dict(models=out,training=sha(base/'protocol.json'),score_code=sha(Path(__file__)),existing_three_way='Previously inspected, exploratory',seven_way='Cohort registered before the 30 held-out physical start histories were generated. Includes all seven goal images and realizable native branches.'))
    while not (root/'counterfactual/features_novel.complete').exists():time.sleep(20)
    cases=[('three',three(root)),('seven',seven(root))];results={}
    for tag,rows in cases:
        results[tag]={}
        for key,meta in out.items():
            ck=torch.load(meta['path'],weights_only=True,map_location='cuda');results[tag][key]=evaluate(root,ck,rows,meta['source'],meta['train'])
    atomic(base/'goals.json',dict(lock=sha(base/'score_lock.json'),results=results))
    print('Finished 18 frozen worlds x 2 metric transplants x 2 physical cohorts',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root)

