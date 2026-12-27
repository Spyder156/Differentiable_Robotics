"""Display the real counterfactual branches available to an outcome-trained boundary."""
import argparse
from base64 import b64encode
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


def image(a):
    stream=io.BytesIO();Image.fromarray(a).save(stream,'JPEG',quality=86)
    return 'data:image/jpeg;base64,'+b64encode(stream.getvalue()).decode()


def build(folder):
    summary=json.loads((folder/'summary.json').read_text())
    design=json.loads((folder/'protocol.json').read_text())
    cases=[c for c in design['cases'] if c['split']=='test'];dest=folder/'viewer';files=dest/'cases';files.mkdir(parents=True,exist_ok=True)
    for i,c in enumerate(cases):
        with np.load(folder/'test'/(c['key']+'.npz')) as r:
            err=np.linalg.norm(r['final_q'][:,:3]-r['target_q'][:3],axis=1)*1000
            data=dict(key=c['key'],condition=c['condition'],task=str(r['task_name']),goal=image(r['rgb_goal']),initial=image(r['rgb_start']),
                arms=[dict(name=str(k),error=float(e),cuts=t.tolist(),image=image(z),residual=image(np.minimum(255,4*np.abs(z.astype(float)-r['rgb_goal'])).astype(np.uint8))) for k,e,t,z in zip(r['arms'],err,r['cuts'],r['rgb_ends'])],
                gates={k:dict(leaf=a['leaf'][i],p=a['probabilities'][i]) for k,a in summary['choices'].items()})
        (files/(c['key']+'.js')).write_text('window.drawTree('+json.dumps(data,separators=(',',':'))+');')
    menu=json.dumps([c['key'] for c in cases]);template=Path(__file__).with_suffix('.html.in').read_text()
    (dest/'index.html').write_text(template.replace('const options=MENU;',f'const options={menu};'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);build(p.parse_args().folder)
