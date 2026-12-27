"""Publish every native off-axis goal and the outcomes of the commands each model chose."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def jpg(frame):
    mem=io.BytesIO()
    Image.fromarray(frame).resize((190,190),Image.Resampling.LANCZOS).save(mem,format='JPEG',quality=88)
    return 'data:image/jpeg;base64,'+base64.b64encode(mem.getvalue()).decode()


def build(root):
    protocol=json.loads((root/'protocol.json').read_text());dest=root/'viewer';cases=dest/'cases';cases.mkdir(exist_ok=True,parents=True)
    methods={}
    for feature,seed,metric,label in [('raw',11,'euclidean_local','DINO · image distance'),('raw',11,'action_local','DINO · motor-calibrated'),
            ('guarded_straight',11,'action_local','Straightened · motor-calibrated'),('raw',11,'euclidean_inverse','Direct inverse model'),
            ('raw',11,'action_privileged','Same-scene calibration · five extra trials')]:
        r=json.loads((root/'results'/f'{feature}_{seed}.json').read_text())
        methods[label]={x['key']:x['choices'] for x in r['rows'][metric]}
    menu=[]
    for row in protocol['cases']:
        key=row['key']
        with np.load(root/'scenes'/(key+'.npz')) as f:
            delta=(f['state'][5:,1,:3]-f['q'][:3])*1000.
            frames=[[jpg(q) for q in path] for path in f['images'][5:]]
            data=dict(key=key,instruction=str(f['instruction']),image=jpg(f['rgb']),frames=frames,positions=delta.tolist(),
                    action=f['actions'][5:,:2].tolist(),methods={k:m[key] for k,m in methods.items()})
        string=json.dumps(data,separators=(',',':'))
        tmp=cases/(key+'.part');tmp.write_text('window.renderNativeTangent('+string+');');tmp.replace(cases/(key+'.js'))
        menu.append(key)
    template=Path(__file__).with_name('dec28_tangent_view.html.in').read_text()
    tmp=dest/'index.part';tmp.write_text(template.replace('/*CASES*/',json.dumps(menu)));tmp.replace(dest/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
