"""Export actual camera frames and training-fitted geometry before and after each boundary mixer."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from dense_evaluate import hard_cuts
from fit_router import context,get_raw
from metric_router import BoundaryRouter,RawProjection
from prepare import DATA
from train import read_episodes


def encode_image(x):
    b=BytesIO();Image.fromarray(x).save(b,format='WEBP',quality=78,method=2);return 'data:image/webp;base64,'+base64.b64encode(b.getvalue()).decode('ascii')


@torch.inference_mode()
def run(action,root,template):
    torch.set_float32_matmul_precision('highest');manifest=json.loads((action/'cache/manifest.json').read_text())['splits'];tr=[manifest['train'][i] for i in np.linspace(0,len(manifest['train'])-1,64,dtype=int)];te=manifest['unseen'][:2];episodes=read_episodes(action/'cache',tr+te,min_length=1);origins={e['ep']:e['start'] for e in json.loads((DATA/'frames224/index.json').read_text())};images=np.load(DATA/'frames224/all_img.npy',mmap_mode='r');tasks=json.loads((DATA/'tasks.json').read_text());models={}
    for source in ['metric','pca192']:
        ck=torch.load(root/'models'/source/'geometry_s11.pt',weights_only=True,map_location='cuda');trained=BoundaryRouter().cuda().eval();trained.load_state_dict(ck['net']);models[source]=(RawProjection(root/'projections'/f'{source}.pt'),trained,ck)
    training={};selected=[]
    for i,e in enumerate(episodes):
        raw=get_raw(e);series={'motor':e['z']};scores={};launches={};T=len(raw)
        for source,(pj,net,ck) in models.items():
            e['visual']=pj(raw);latent=context(net,[e],ck['language']);values=net.scores(latent,'geometry');series[source+'_visual']=e['visual'];series[source+'_mixed']=latent[0];scores[source]=values[0].cpu().numpy().round(5).tolist();launches[source]=np.flatnonzero(hard_cuts(values,net,'geometry',ck['threshold'],'learned',10)[0]).tolist()
        if i<len(tr):
            for k,x in series.items():training.setdefault(k,[]).append(x[np.linspace(0,T-1,8,dtype=int)])
        else:
            first=origins[e['id']];selected.append((dict(id=e['id'],task=tasks[str(e['task'])],rgb=[encode_image(v) for v in images[first:first+T]],cuts=launches,turns=scores,finger=((e['q'][:,6]-e['q'][:,7])*1000).cpu().numpy().round(2).tolist()),series))
    axes={}
    for k,x in training.items():
        x=torch.cat(x);mu=x.mean(0);torch.manual_seed(761);_,S,V=torch.pca_lowrank(x-mu,q=8,center=False,niter=4);axes[k]=(mu,V[:,:3])
    out=[]
    for info,series in selected:
        info['paths']={k:((x-axes[k][0])@axes[k][1]).cpu().numpy().round(4).tolist() for k,x in series.items()};out.append(info)
    metrics=json.loads((root/'results/summary.json').read_text());jitter=json.loads((root/'jitter/summary.json').read_text());obj=dict(episodes=out,accuracy={k:v['average'] for k,v in metrics['metrics'].items()},jitter=jitter['table']);(root/'index.html').write_text(template.read_text().replace('/*DATA*/',json.dumps(obj,separators=(',',':')).replace('</','<\\/')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',type=Path);p.add_argument('study',type=Path);p.add_argument('template',type=Path);a=p.parse_args();run(a.action,a.study,a.template)
