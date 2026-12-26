"""Inspect the physical fork, signed paths and query-specific attention on identical images."""
import argparse,base64,io,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def jpeg(x):
    f=io.BytesIO();Image.fromarray(x).save(f,format='JPEG',quality=76);return base64.b64encode(f.getvalue()).decode()


def run(root,endpoint):
    module=Path(__file__).resolve().parents[2]/'sim/dec27_outcome';sys.path.insert(0,str(module))
    from goal_query import Reader
    d=root/'fork';issued=json.loads((d/'issued.json').read_text());results=json.loads((d/'results.json').read_text());pixel=json.loads((d/'pixel/results.json').read_text())
    ids=issued['ids'];records=[]
    for i in range(0,len(ids),2):
        name=ids[i].rsplit('_',1)[0];assert ids[i:i+2]==[name+'_white',name+'_red']
        y=json.loads((endpoint/(name+'.json')).read_text())
        with np.load(endpoint/(name+'.npz')) as f:rgb=[jpeg(v) for v in f['rgb'][1::2]]
        with np.load(endpoint/(name+'_terminal.npz')) as f:ends=[jpeg(v) for v in f['rgb']]
        records.append(dict(name=name,condition=y['condition'],rgb=rgb,terminal=ends,success=y['success'],models={}))
    with np.load(d/'test_clean.npz') as data,torch.inference_mode():
        assert list(data['ids'])==ids
        for src in ['raw','ema','inertia']:
            ck=torch.load(d/'models'/f'{src}_query_geometry_11.pt',map_location='cpu',weights_only=True);net=Reader(528,'query_geometry');net.load_state_dict(ck['model']);net.eval()
            x=(torch.from_numpy(data[src])-ck['mu'])/ck['sd'];s,_,plane=net(x)
            keys=net.key(x[:,:,:-16].reshape(len(x),16,16,32));qry=net.q(x[:,:,-1:]).reshape(len(x),16,2,32)
            att=(qry@keys.transpose(-1,-2)/3.).softmax(-1)[:,:,0]
            for i,r in enumerate(records):
                k=2*i;r['models'][src]=dict(plane=plane[k:k+2].tolist(),turn=s[k:k+2].tolist(),attention=att[k:k+2].tolist(),
                    signed=[issued['arms'][src+'_query_geometry_clean_ensemble']['threshold'][a] for a in [k,k+1]],
                    direct=[issued['arms'][src+'_query_scalar_clean_ensemble']['threshold'][a] for a in [k,k+1]])
    rows={}
    for c in ['nominal','wide','offset','all']:
        rows[c]={}
        for src in ['raw','ema','inertia']:
            for m in ['geometry','scalar']:
                rows[c][src+'_'+m]={k:results[c][src+'_query_'+m+'_clean_ensemble'][k] for k in ['threshold','half','paired']}
    psummary={k:pixel['all'][k]['half']['success'] for k in pixel['all'] if k.endswith('_clean')}
    (root/'fork.html').write_text(Path(__file__).with_name('fork.html').read_text().replace('/*DATA*/null',json.dumps(dict(records=records,results=rows,pixel=psummary),separators=(',',':'))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('endpoints',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root,a.endpoints)

