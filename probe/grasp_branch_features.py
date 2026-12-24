"""Extract aligned, causal single-frame observations for grasp-branch policies."""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from grasp_state import Features


CHECKPOINT = Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')


class BranchFeatures:
    """Frozen class token plus pooled spatial tokens, one vector per RGB frame."""

    def __init__(self, sources=('raw','inertia'), device='cuda', batch_size=32):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.models = {}
        for source in sources:
            if source not in ('raw', 'inertia'):
                raise ValueError(f'Unknown feature source {source}')
            self.models[source] = Features(CHECKPOINT if source == 'inertia' else None).eval().to(self.device)
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, rgb):
        rgb = np.asarray(rgb)
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not len(rgb):
            raise ValueError('Expected a nonempty uint8 RGB history with shape T,H,W,3')
        results = {name: [] for name in self.models}
        for start in range(0, len(rgb), self.batch_size):
            frames = [np.asarray(Image.fromarray(frame).resize((224, 224), Image.Resampling.BICUBIC))
                      for frame in rgb[start:start+self.batch_size]]
            x = torch.from_numpy(np.stack(frames)).to(self.device).permute(0,3,1,2).float()/255
            x = (x-self.mean)/self.std
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type=='cuda'):
                for name, model in self.models.items():
                    results[name].append(model(x).half().cpu().numpy())
        return {name: np.concatenate(parts) for name, parts in results.items()}


def extract(paths, out, enc):
    out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths):
        dest = out / path.name
        stamp = [path.stat().st_size, path.stat().st_mtime_ns]
        if dest.exists():
            with np.load(dest) as existing:
                if 'source_stamp' in existing and existing['source_stamp'].tolist() == stamp:
                    continue
        with np.load(path) as sample:
            result = enc(sample['rgb'])
        temp = dest.with_suffix('.part')
        with temp.open('wb') as handle:
            np.savez(handle, source_stamp=stamp, **result)
        temp.replace(dest)
        if i % 20 == 0:
            print(i+1, 'of', len(paths), path.name, flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path, help='Root containing grasp history NPZ files')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expected', type=int, help='Wait for this many atomically published histories')
    args = parser.parse_args()
    model = BranchFeatures()
    processed = set()
    while True:
        paths = sorted(args.samples.glob('i[0-9][0-9][0-9]_s[0-9][0-9].npz'))
        pending = [p for p in paths if p not in processed]
        if pending:
            extract(pending, args.out, model)
            processed.update(pending)
            print('feature histories ready',len(processed),flush=True)
        if args.expected is None or len(processed) >= args.expected:
            break
        time.sleep(4)
