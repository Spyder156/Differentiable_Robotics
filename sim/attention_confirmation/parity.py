"""Replay genuine held demonstration windows and compare the current camera runtime."""
import hashlib, json
from pathlib import Path

import numpy as np
import torch

from network import Camera, CameraTail, InertiaRefiner
from train import cost, features, words, write_json


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    cam = Camera(root).cuda().eval()
    source_ids = set(json.loads((root/'pilot_protocol.json').read_text())['source_public_ids'])
    path = next(p for p in sorted((root/'calibration').glob('*.npz')) if int(p.stem.split('_')[1]) not in source_ids)
    task, ep = (int(v) for v in path.stem.split('_')[1:])
    with np.load(path) as z:
        images = torch.as_tensor(z['rgb'], device='cuda')
        robot, plan, target = (torch.as_tensor(z[k], device='cuda') for k in ('robot','plan','actions'))
        ticks = z['ticks'].copy()
    n = len(ticks)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h = cam.prefix(images.flatten(0,2)).reshape(n,3,2,65,768)
    rows = {}
    for name in ('frozen','joint'):
        weight = root/'fit'/f'{name}_11.pt'
        ck = torch.load(weight, map_location='cpu', weights_only=True)
        net = InertiaRefiner(words(root)).cuda().eval()
        net.load_state_dict(ck['net'])
        import copy
        tail = copy.deepcopy(CameraTail(cam)).cuda().eval()
        if ck['tail'] is not None:
            tail.load_state_dict(ck['tail'])
        region = features(tail,h)
        # Frozen training cached region values in BF16. Reproduce live inference.
        out,_,latent = net((region,torch.full((n,),task,device='cuda')),robot,plan)
        calc = np.stack([cost(plan+a*(out[:,-1]-plan),target) for a in (0,.25,.50,1)],axis=1)
        with np.load(weight.with_suffix('.npz')) as old:
            idx = [np.flatnonzero((old['task']==task)&(old['episode']==ep)&(old['ticks']==t)).item() for t in ticks]
            expected = old['errors'][idx]
        if not np.isfinite(calc).all() or not np.array_equal(calc[:,0],expected[:,0]):
            raise ValueError((name,'Stock proposal or target changed'))
        if not torch.isfinite(latent).all():
            raise ValueError((name,'Nonfinite observed context'))
        rows[name] = dict(mean_arm_error_delta=float(np.mean(abs(calc[:,:,0]-expected[:,:,0]))),
                          max_arm_error_delta=float(np.max(abs(calc[:,:,0]-expected[:,:,0]))),
                          max_jaw_fraction_delta=float(np.max(abs(calc[:,:,1]-expected[:,:,1]))),
                          checkpoint=hashlib.sha256(weight.read_bytes()).hexdigest())
        if rows[name]['max_arm_error_delta']>.01:
            raise ValueError((name,'Unexpected visual runtime drift',rows[name]))
    write_json(root/'camera_parity.json',dict(source=path.name,ticks=ticks.tolist(),windows=n,
                 torch=torch.__version__,device=torch.cuda.get_device_name(),rows=rows))

if __name__=='__main__':
    main()
