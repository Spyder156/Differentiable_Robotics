"""Show actual expert frames, all eleven candidate costs, and causal split decisions."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image


def image(x):
    b=BytesIO();Image.fromarray(x).save(b,format='WEBP',quality=82,method=2)
    return 'data:image/webp;base64,'+base64.b64encode(b.getvalue()).decode()


def run(root,data,template):
    summary=json.loads((root/'results/summary.json').read_text());pred={}
    for mode in ['geometry','free']:
        with np.load(root/'results/isolation'/f'{mode}_s11.npz') as f:
            rows=f['info'];costs=f['curve'];pred[mode]=f['cut']
    frames=np.load(data/'frames224/all_img.npy',mmap_mode='r');index={r['ep']:r['start'] for r in json.loads((data/'frames224/index.json').read_text())};tasks=json.loads((data/'tasks.json').read_text());episodes=[]
    for ep in np.unique(rows[:,0])[:2]:
        ind=np.flatnonzero(rows[:,0]==ep);base=index[int(ep)];blocks=[]
        for i in ind:
            _,task,t=rows[i];block=frames[base+t:base+t+20]
            blocks.append(dict(start=int(t),rgb=[image(x) for x in block],cost=costs[i].tolist(),geometry=int(pred['geometry'][i]),free=int(pred['free'][i])))
        episodes.append(dict(id=int(ep),task=tasks[str(int(rows[ind[0],1]))],blocks=blocks))
    obj=dict(episodes=episodes,blocks=summary['blocks'],metrics={k:v['average'] for k,v in summary['metrics'].items()},paired=summary['paired']);html=template.read_text().replace('/*DATA*/',json.dumps(obj,separators=(',',':'),allow_nan=False).replace('</','<\\/'));(root/'index.html').write_text(html)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('template',type=Path);a=p.parse_args();run(a.root,a.data,a.template)
