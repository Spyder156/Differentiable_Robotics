"""Publish time-synchronized camera and denoising traces of prespecified native starts."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


def encode(frame):
    buf=io.BytesIO();Image.fromarray(frame).save(buf,format='JPEG',quality=76)
    return base64.b64encode(buf.getvalue()).decode()


def build(h):
    root=h/'dec28_clock';spec=json.loads((root/'protocol.json').read_text());episodes={}
    for key in ('object_t01_i17','90_t16_i17'):
        arms={}
        for mode in spec['modes']:
            file=root/'natural'/(key+'_'+mode+'.npz')
            if not file.is_file():return False
            with np.load(file) as f:
                arm={k:f[k].tolist() for k in ('steps','success','frame_times','cuts','chosen','requested','profiles','instruction','motion')}
                for view in ('rgb','wrist'):arm[view]=[encode(y) for y in f[view]]
                arms[mode]=arm
        episodes[key]=arms
    page=Path(__file__).with_name('dec28_flow_view.html.in').read_text().replace('/*DATA*/',json.dumps(episodes,separators=(',',':')))
    out=h/'dec28-flow.html';tmp=out.with_suffix('.tmp');tmp.write_text(page);tmp.replace(out);return True


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('hdd',type=Path);build(ap.parse_args().hdd)
