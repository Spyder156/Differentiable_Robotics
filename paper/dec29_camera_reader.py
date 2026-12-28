"""Show paired actual images and source-colored 4x4 INERTIA grid outputs."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

def uri(a,fmt='JPEG'):
    stream=io.BytesIO();Image.fromarray(a).save(stream,fmt,quality=90)
    return 'data:image/'+('jpeg' if fmt=='JPEG' else 'png')+';base64,'+base64.b64encode(stream.getvalue()).decode()

def build(root):
    data=[]
    tasks_file=root.parent/'dec29_workers/cache/vision/workspace/aktok/tasks.json'
    names=json.loads(tasks_file.read_text()) if tasks_file.is_file() else {}
    with np.load(root/'feature_examples.npz') as f:
        for task in (0,3,8):
            item=dict(task=names.get(str(task),'LIBERO-10 task '+str(task)),index=f['index'+str(task)].tolist(),
                      rgb=[uri(im) for im in f['rgb'+str(task)]])
            for phase in ('frozen','joint'):
                k=phase+str(task)
                item[phase]=dict(grid=[uri(im,'PNG') for im in f[k+'_grid']],
                                 turn=f[k+'_turn'].tolist(),cut=int(f[k+'_cut']))
            data.append(item)
        var=float(f['source_color_variance'])
    template=Path(__file__).with_suffix('.html.in').read_text().replace('/*DATA*/',json.dumps(data,separators=(',',':'))).replace('COLORVAR',f'{var:.1%}')
    (root/'features.html').write_text(template)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
