"""Install a trained vision continuation for a separately registered native study."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import torch

import native_inertia
from rollout import digest


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--adapt-vision',type=Path,required=True)
    extra,rest=parser.parse_known_args()
    if '--inertia' not in rest:
        raise ValueError('An adapted visual run requires --inertia')
    if '--lock' in rest:
        path=Path(rest[rest.index('--lock')+1])
        sources=json.loads(path.read_text())['source_sha256']
        required=(Path(__file__),extra.adapt_vision)
        for name in required:
            if not any(Path(k).resolve()==name.resolve() and v==digest(name) for k,v in sources.items()):
                raise ValueError('Missing adapted-vision registration for '+str(name))
    base=native_inertia.OnlineInertia
    class AdaptedInertia(base):
        def __init__(self,device='cuda'):
            super().__init__(device)
            checkpoint=torch.load(extra.adapt_vision,map_location='cpu',weights_only=True)
            update=checkpoint['vision']
            original=self.encoder.state_dict()
            if not update or any(k not in original or original[k].shape!=v.shape or not torch.isfinite(v).all()
                                 for k,v in update.items()):
                raise ValueError('Adapted encoder must match every saved vision parameter by name and shape')
            state=self.encoder.load_state_dict(update,strict=False)
            if state.unexpected_keys:
                raise ValueError('Unexpected adapted vision parameters')
            print('Applied',len(update),'vision tensors from',extra.adapt_vision,flush=True)
    native_inertia.OnlineInertia=AdaptedInertia
    entry=Path(__file__).with_name('rollout.py')
    sys.argv=[str(entry),*rest]
    runpy.run_path(str(entry),run_name='__main__')


if __name__=='__main__':
    main()
