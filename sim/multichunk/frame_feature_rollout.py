"""Supply trained frame-local visual features to a frozen native controller."""
import argparse
import json
from pathlib import Path
import runpy
import sys

import native_anchor
import native_inertia
from rollout import digest


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--encoder-study', type=Path, required=True)
    parser.add_argument('--frame-source', choices=['relation', 'pca_anchor'], required=True)
    args, rest = parser.parse_known_args()
    if '--inertia' not in rest or '--mask-inertia' in rest:
        raise ValueError('Frame features require an unmasked fusion condition')
    import frame_fusion
    import model
    ck = args.encoder_study / ('models/relation_s11.pt' if args.frame_source == 'relation' else 'pca.pt')
    if '--lock' in rest:
        lock = Path(rest[rest.index('--lock') + 1])
        sources = json.loads(lock.read_text())['source_sha256']
        for path in map(Path, [__file__, frame_fusion.__file__, model.__file__, ck]):
            if sources.get(str(path.resolve()), sources.get(str(path))) != digest(path):
                raise ValueError(f'Frame fusion source missing from freeze: {path}')
    pending = {}
    original = native_anchor.AnchorAssets.vision_batch

    def extract(self, images):
        feats = original(self, images)
        for im, feat in zip(images, feats):
            if id(im) in pending:
                raise RuntimeError('Observation reused before its features were consumed')
            pending[id(im)] = (im, feat)
        return feats

    class PerFrame:
        def __init__(self, device='cuda'):
            self.adapter = frame_fusion.FrameFeatureAdapter(args.encoder_study, args.frame_source, device)

        def __call__(self, image):
            original_image, feature = pending.pop(id(image))
            if original_image is not image:
                raise RuntimeError('Frame identity mismatch')
            return self.adapter(feature).reshape(2304)

    native_anchor.AnchorAssets.vision_batch = extract
    native_inertia.OnlineInertia = PerFrame
    entry = Path(__file__).with_name('rollout.py')
    sys.argv = [str(entry), *rest]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
