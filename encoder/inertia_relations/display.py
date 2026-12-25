"""Export a portable visual comparison with projections fitted on source demonstrations."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from prepare import DATA, protocol
from readouts import Source, load_demos

NAMES = ['raw_dino', 'ema_dino', 'inertia_v1c', 'pca_anchor', 'no_relation_s11', 'relation_s11']


def projection(x):
    mean = x.mean(0)
    centered = x - mean
    torch.manual_seed(1921)
    _, _, axes = torch.pca_lowrank(centered, q=8, center=False, niter=4)
    basis = axes[:, :3]
    projected = centered @ basis
    quantiles = torch.quantile(projected, projected.new_tensor([.02,.98]), dim=0)
    return mean, basis, quantiles


def patch_tokens(vector):
    width = 768 if vector.shape[1] == 13056 else 128
    return vector[:, -16*width:].reshape(len(vector),16,width)


def compress_image(x):
    stream = BytesIO()
    Image.fromarray(x).save(stream, format='WEBP', quality=74, method=2)
    return 'data:image/webp;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


@torch.inference_mode()
def build(root, template):
    splits, _ = protocol(root)
    indices = np.linspace(0,len(splits['train'])-1,64,dtype=int)
    training = load_demos([splits['train'][i] for i in indices])
    test = load_demos(splits['unseen'][:2])
    frames = np.load(DATA/'frames224/all_img.npy',mmap_mode='r')
    offsets = {r['ep']:r['start'] for r in json.loads((DATA/'frames224/index.json').read_text())}
    tasks = json.loads((DATA/'tasks.json').read_text())
    report = json.loads((root/'results/summary.json').read_text())['table']
    episodes = []
    for e in test:
        start=offsets[e['id']]; images=[compress_image(im) for im in frames[start:start+len(e['a'])]]
        episodes.append(dict(id=e['id'], task=tasks[str(e['task'])], images=images, features={}, grip=e['a'][:,6].cpu().tolist()))
    projectors = {}
    for name in NAMES:
        src=Source(root,name)
        if name!='ema_dino':
            sampled=[]
            for e in training:
                tt=np.linspace(0,len(e['a'])-1,8,dtype=int)
                sampled.append(src.encode(e['raw'][tt],e['inertia'][tt]))
            x=torch.cat(sampled); patches=patch_tokens(x)
            projectors[name]=(projection(x),projection(patches.flatten(0,1)))
        episode_axes,color_axes=projectors['raw_dino' if name=='ema_dino' else name]
        for e,row in zip(test,episodes):
            x=src.encode(e['raw'],e['inertia']); mu,axes,_=episode_axes
            xyz=(x-mu)@axes; mu,axes,q=color_axes; color=(patch_tokens(x)-mu)@axes
            rgb=(255*((color-q[0])/(q[1]-q[0]).clamp_min(1.e-8)).clamp(0,1)).round().to(torch.uint8)
            row['features'][name]=dict(xyz=xyz.cpu().numpy().round(3).tolist(), patches=base64.b64encode(rgb.cpu().numpy().tobytes()).decode('ascii'))
    dataset=dict(episodes=episodes,table=report,source_ids=[e['id'] for e in training]); payload=json.dumps(dataset,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    svg=template.with_name('architecture.svg').read_text(); (root/'architecture.svg').write_text(svg)
    html=template.read_text().replace('<!--FIGURE-->',svg).replace('/*EPISODES*/',payload)
    (root/'index.html').write_text(html)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('template',type=Path);a=parser.parse_args();build(a.root,a.template)
