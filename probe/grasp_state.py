"""Compare object-state information and one-pixel jitter on paired simulator renders."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model


class Features(nn.Module):
    def __init__(self, checkpoint=None, backbone_config=None):
        super().__init__()
        if backbone_config is None:
            self.backbone = Dinov2Model.from_pretrained('facebook/dinov2-base',local_files_only=True)
        else:
            if checkpoint is None:
                raise ValueError('A trained backbone is required with a config-only initialization')
            self.backbone = Dinov2Model(Dinov2Config.from_json_file(str(backbone_config)))
        self.inertia = checkpoint is not None
        if self.inertia:
            self.cls = nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,256))
            self.grid = nn.Linear(768,128)
            ck = torch.load(checkpoint,weights_only=True,map_location='cpu')
            self.backbone.load_state_dict(ck['backbone'])
            self.cls.load_state_dict(ck['head_cls'])
            self.grid.load_state_dict(ck['head_grid'])

    def forward(self,x):
        tokens = self.backbone(pixel_values=x).last_hidden_state
        grid = F.adaptive_avg_pool2d(tokens[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4)
        grid = grid.permute(0,2,3,1).reshape(-1,16,768)
        cls = tokens[:,0]
        if self.inertia:
            cls,grid = self.cls(cls),self.grid(grid)
        return torch.cat([cls,grid.flatten(1)],1)


def paired_probe(held, empty, shifted_held, shifted_empty, groups):
    """Ridge classifier with paired observations kept together and entire task held out."""
    results = {}
    for rank in (3,7,None):
        records = []
        retained = []
        for group in sorted(set(groups)):
            test = np.array([g==group for g in groups])
            train = np.concatenate([held[~test],empty[~test]])
            y = np.repeat([1.,-1.],(~test).sum())
            mu = train.mean(0)
            x = train-mu
            val = np.concatenate([held[test],empty[test],shifted_held[test],shifted_empty[test]])-mu
            # Dual eigendecomposition avoids a square feature-dimensional covariance.
            k = x@x.T
            v,u = np.linalg.eigh(k)
            keep = np.flatnonzero(v > max(v.max()*1e-7,1e-12))
            if rank is not None:
                keep = keep[-rank:]
            if rank is not None:
                directions = x.T @ (u[:,keep] / np.sqrt(v[keep]))
                difference = held[test] - empty[test]
                signal = np.linalg.norm(difference @ directions, axis=1)**2
                retained.extend(signal / np.maximum(np.linalg.norm(difference,axis=1)**2,1e-15))
            reg = np.trace(k)/len(k)*.01
            w = x.T@(u[:,keep]@((u[:,keep].T@y)/(v[keep]+reg)))
            h,e,sh,se = np.split(val@w,4)
            records.extend(zip(h,e,sh,se))
        h,e,sh,se = np.asarray(records).T
        results[str(rank or 'all')] = dict(accuracy=float(((h>0).mean()+(e<0).mean())/2),
                    shifted_accuracy=float(((sh>0).mean()+(se<0).mean())/2),
                    paired_ranking=float(np.mean((h>e)+0.5*(h==e))))
        if retained:
            results[str(rank)]['median_pair_energy_fraction'] = float(np.median(retained))
    return results


@torch.inference_mode()
def run(args):
    paths = sorted(p for directory in args.pairs for p in directory.glob('*.npz'))
    if not paths or len(set(p.stem for p in paths)) != len(paths):
        raise ValueError('Missing or duplicated grasp pairs')
    output = {}
    mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    for name,ck in [('DINO',None),('INERTIA',args.checkpoint)]:
        model = Features(ck).cuda().eval()
        rows,emb = [],[]
        for path in paths:
            with np.load(path) as pair:
                small = 'offset' in pair
                ims = [pair[k] for k in ('held','empty')]
                if small:
                    ims.append(pair['offset'])
                converted = [np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in ims]
                x = torch.from_numpy(np.stack(converted)).cuda().permute(0,3,1,2)/255
                shifted = F.pad(x[:2],(1,0,1,0),mode='replicate')[:,:,:-1,:-1]
                h = model((torch.cat([x[:2],shifted,x[2:]])-mean)/std).float().cpu().numpy()
                jitter = float(np.linalg.norm(h[0]-h[2]))
                dist = float(np.linalg.norm(h[0]-h[1]))
                rows.append(dict(id=path.stem,object=str(pair['name']),lift=float(pair['lift']),
                                 observation_mae=float(pair['observation_mae']),
                                 object_over_jitter=dist/max(jitter,1e-9),
                                 offset_over_jitter=float(np.linalg.norm(h[4]-h[0]))/max(jitter,1e-9) if small else None))
                emb.append(h[:4])
        a,b,sa,sb = np.stack(emb).transpose(1,0,2).astype('float64')
        groups = [r['id'].rsplit('_',1)[0] for r in rows]
        probe = paired_probe(a,b,sa,sb,groups)
        objects = [r['object'] for r in rows]
        object_probe = paired_probe(a,b,sa,sb,objects)
        output[name] = dict(pairs=rows,probe=probe,held_out_object=object_probe)
        print(name,len(rows),len(set(groups)),probe,flush=True)
        del model
    args.out.write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',type=Path,nargs='+',required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
