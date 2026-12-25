"""Build a self-contained viewer for every held-out physical event and camera nuisance."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
from prepare import translated


def webp(x):
    f=BytesIO();Image.fromarray(x).save(f,format='WEBP',quality=87,method=2);return 'data:image/webp;base64,'+base64.b64encode(f.getvalue()).decode()


def crop_at_event(a,b,width=72):
    d=np.maximum(abs(a.astype('float32')-b.astype('float32')).mean(-1)-3,0);v=np.pad(d,((1,0),(1,0))).cumsum(0).cumsum(1);energy=v[width:,width:]+v[:-width,:-width]-v[width:,:-width]-v[:-width,width:];y,x=np.unravel_index(energy.argmax(),energy.shape);return [int(x),int(y),width]


def run(root,template):
    result=json.loads((root/'physical/analysis/test.json').read_text());state=json.loads((root/'results/summary.json').read_text())['table'];episodes=[]
    for r in result['scenes']:
        with np.load(root/'physical/episodes'/f"{r['key']}.npz") as f:
            hold=f['hold'];alternatives=[hold,f['close'],f['translate'],np.stack([translated(z,1,0) for z in hold])];roi=crop_at_event(hold[-1],alternatives[1][-1]);photo=[];diff=[]
            for pos,z in enumerate(alternatives):
                photo.append([webp(frame) for frame in z]);diff.append([webp((6*abs(frame.astype('int16')-ref.astype('int16'))).clip(0,255).astype('uint8')) for frame,ref in zip(z,hold)])
        episodes.append(dict(id=r['key'],physical=r['physical'],models=r['methods'],rgb=photo,diff=diff,roi=roi))
    data=dict(episodes=episodes,bench=state,native=result['methods']);html=template.read_text().replace('/*RECORDS*/',json.dumps(data,allow_nan=False,separators=(',',':')).replace('</','<\\/'));(root/'index.html').write_text(html)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('template',type=Path);a=p.parse_args();run(a.root,a.template)
