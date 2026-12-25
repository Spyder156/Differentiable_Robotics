"""Evaluate sealed visual fusion controllers on complete task-held-out observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from anchor import BASE, components
from frame_fusion import FrameFeatureAdapter, add_features
from multichunk import Mixer
from offline import evaluate
from summary import difference, model_summary
from train import read_episodes


def run(study, action_root):
    sealed = json.loads((study / 'fusion_models/freeze.json').read_text())
    manifest = json.loads((action_root / 'cache/manifest.json').read_text())
    pol, dec = components('cuda')
    with np.load(BASE / 'norm.npz') as f:
        norm = {key: torch.tensor(value, device='cuda').float() for key, value in f.items()}
    out = study / 'fusion_results'
    out.mkdir(exist_ok=True)
    metrics = {}
    for source in ['pca_anchor', 'relation']:
        data = read_episodes(action_root / 'cache', manifest['splits']['unseen'], min_length=1)
        add_features(data, FrameFeatureAdapter(study, source))
        for mode in ['geometry', 'free']:
            records = []
            for seed in [11, 22, 33]:
                name = f'{mode}_s{seed}'
                key = f'{source}/{name}.pt'
                checkpoint = study / 'fusion_models' / key
                if sha256(checkpoint.read_bytes()).hexdigest() != sealed['models'][key]:
                    raise ValueError(f'Checkpoint changed: {key}')
                path = out / f'{source}_{name}.json'
                if not path.exists():
                    ck = torch.load(checkpoint, map_location='cuda', weights_only=True)
                    model = Mixer(2304).cuda().eval()
                    model.load_state_dict(ck['model'])
                    rows = evaluate(model, mode, ck['threshold'], data, pol, dec, norm)
                    tmp = path.with_suffix('.part')
                    tmp.write_text(json.dumps(rows, allow_nan=False))
                    tmp.replace(path)
                records.append(json.loads(path.read_text()))
                print('scored', source, name, flush=True)
            for arm in records[0][0]['arms']:
                metrics[f'{source}_{mode}_{arm}'] = model_summary(records, arm)
        del data
    old = json.loads((action_root / 'offline/summary.json').read_text())['unseen']['metrics']
    metrics.update({k: old[k] for k in ['fixed_native', 'geometry_quota40', 'free_quota40', 'fusion_geometry_quota40', 'fusion_free_quota40']})
    pairs = [(f'relation_{m}_quota40', b) for m in ('geometry','free') for b in (f'pca_anchor_{m}_quota40', f'fusion_{m}_quota40', f'{m}_quota40', 'fixed_native', f'relation_{m}_masked_yoked_quota40')]
    pairs.append(('relation_geometry_quota40', 'relation_free_quota40'))
    paired = {f'{a}_minus_{b}': difference(metrics[a],metrics[b]) for a,b in pairs}
    (out/'summary.json').write_text(json.dumps(dict(utc_frozen=sealed['utc'], metrics=metrics, paired=paired), indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('action_root',type=Path)
    args=parser.parse_args()
    run(args.study,args.action_root)
