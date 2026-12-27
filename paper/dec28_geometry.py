"""Compare four real image trajectories in a shared projection anchored on training demos."""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch


@torch.no_grad()
def build(h):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'encoder/dec28_straight'))
    from straight_model import VisualEncoder
    root=h/'dec28_straight';ex=h/'dec27_repr/example';meta=json.loads((ex/'example.json').read_text())
    design=json.loads((h/'dec27_repr/design.json').read_text())['splits']
    # Two fixed source episodes per training task, and no frames from the example in the basis.
    train=sorted(design['train'],key=lambda r:(r['task'],r['id']))
    reference=set()
    for t in sorted({r['task'] for r in train}):
        reference.update(r['file'] for r in [q for q in train if q['task']==t][:2])
    example=next(r['file'] for r in design['unseen'] if r['id']==meta['episode'])
    source=[];demo=None
    with tarfile.open(root/'episodes.tar') as tar:
        for member in tar:
            name=Path(member.name).name
            if name not in reference and name!=example:continue
            with np.load(io.BytesIO(tar.extractfile(member).read())) as record:
                if name==example:demo=torch.tensor(record['raw'][:meta['ticks']],dtype=torch.float32)
                else:source.append(torch.tensor(record['raw'][::8,0],dtype=torch.float32))
    if len(source)!=len(reference) or demo is None:raise ValueError('Missing archived frames')
    cov=torch.cov(torch.cat(source).T)
    _,eig=torch.linalg.eigh(cov);pca=eig[:,-3:].flip(1)
    series={}
    for label,ck in [('Projected DINO',None),('Prediction only','guarded/models/small_prediction_11.pt'),('Straightened','models/small_straight_11.pt'),('Guarded straightened','guarded/models/small_straight_11.pt')]:
        z=demo
        if ck:
            record=torch.load(root/ck,map_location='cpu',weights_only=True)
            enc=VisualEncoder(record['large']);enc.load_state_dict(record['encoder']);z=enc.eval()(demo)
        z=z[:,0];x=(z-z[:1])@pca
        s=torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
        velocity=z.diff(dim=0)
        turn=(1-torch.nn.functional.cosine_similarity(velocity[:-1],velocity[1:],dim=-1)).mean()
        series[label]=dict(x=x.tolist(),rank=float(s.sum()**2/s.square().sum()),turn=float(turn),fraction=float(x.var(0).sum()/z.var(0).sum()))
    rows=meta['frames'];pictures=['data:image/jpeg;base64,'+base64.b64encode((ex/f'frame_{t:03}.jpg').read_bytes()).decode() for t in rows]
    payload=dict(series=series,frames=rows,images=pictures,instruction=meta['instruction'],source=len(source))
    page=Path(__file__).with_name('dec28_geometry.html.in').read_text().replace('/*PAYLOAD*/',json.dumps(payload,separators=(',',':')))
    target=h/'dec28-geometry.html';tmp=target.with_suffix('.tmp');tmp.write_text(page);tmp.replace(target)
    (root/'geometry_example.json').write_text(json.dumps(dict(episode=meta['episode'],source=sorted(reference),series=series),indent=1))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('hdd',type=Path);torch.set_num_threads(2);build(ap.parse_args().hdd)
