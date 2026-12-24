"""Transfer frozen view-consistency models to fresh layouts and out-of-range shifts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import make_batch,read_manifest
from grasp_branch_features import BranchFeatures
from grasp_camera_jitter import shift
from twin_gate import choose
from view_training import ViewPolicy,scores


def run(root):
    archive=root/'view_training'
    lock=json.loads((archive/'lock.json').read_text())
    rows=read_manifest(root/'motor/fresh/test.jsonl')
    assert len(rows)==96
    ids=[r['id'] for r in rows]
    ck={s:torch.load(root/'models'/(s+'_geometry_both.pt'),map_location='cuda',weights_only=True) for s in ('raw','inertia')}
    models={};cuts={}
    for src in ck:
        for name in ['base','clean','paired']:
            path=archive/(src+'_'+name+'.pt')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==lock['checkpoints'][path.name]
            loaded=torch.load(path,map_location='cuda',weights_only=True)
            ens=[]
            for i,w in enumerate(loaded['models']):
                m=ViewPolicy(ck[src],i).cuda().eval();m.load_state_dict(w);ens.append(m)
            models[src,name]=ens;cuts[src,name]=loaded['threshold']
    enc=BranchFeatures()
    preds=[]
    for radius in [0,3,5]:
        data={s:{} for s in ck}
        for path in sorted({r['path'] for r in rows}):
            with np.load(root/'motor/fresh'/path) as z:rgb=z['rgb'];q=z['proprio'];a=z['prev_action']
            seed=int.from_bytes(hashlib.sha256((path+'317').encode()).digest()[:4],'big')
            features=enc(shift(rgb,radius,seed) if radius else rgb)
            for src in ck:
                tr=ck[src]['transform'];v=torch.from_numpy(features[src].astype('float32')).cuda()
                data[src][path]=(((v-tr['vmean'])@tr['basis']/tr['vsd']).clamp(-8,8),q,a)
        for (src,name),ensemble in models.items():
            ds=[data[src][r['path']] for r in rows]
            inp=make_batch([(np.empty((len(q),0),np.float32),q,a) for _,q,a in ds],ck[src]['transform'],
                           [ck[src]['meta']['goals'].index(r['instruction']) for r in rows])
            inp['vision']=torch.stack([v for v,_,_ in ds])
            decisions=choose(scores(ensemble,ids,inp),cuts[src,name])
            preds.append(dict(radius=radius,source=src,training=name,ids=ids,choices=[r['replan'] for r in decisions]))
    path=archive/'fresh_decisions.json'
    with path.open('x') as f:json.dump(preds,f)
    print('frozen',len(preds),flush=True)


def evaluate(root):
    path=root/'view_training'
    preds=json.loads((path/'fresh_decisions.json').read_text())
    result=[]
    for row in preds:
        successes={};bits=row['choices'];ids=row['ids']
        clean=next(r['choices'] for r in preds if r['source']==row['source'] and r['training']==row['training'] and not r['radius'])
        for exe in ('scripted','learned'):
            directory=root/'motor/fresh'/exe
            total=0
            for uid,b in zip(ids,bits):
                base,color=uid.rsplit('_',1);j=('white','red').index(color)
                total+=int(json.loads((directory/(base+'.json')).read_text())['success'][j+1 if b else 0][j])
            successes[exe]=total
        result.append(dict(source=row['source'],training=row['training'],radius=row['radius'],placed=successes,
                           calls=sum(bits),flips=sum(a!=b for a,b in zip(clean,bits))))
    (path/'fresh_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['run','evaluate']);p.add_argument('root',type=Path)
    a=p.parse_args();(run if a.stage=='run' else evaluate)(a.root)
