"""Interleaved wall-clock latency through the complete native v1c feature route."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from precision_features import PrecisionCamera,grid
from train import atomic


@torch.inference_mode()
def run(root):
    work=root/'precision_physical'
    while not ((work/'fp16/native_results.json').exists() and (work/'latency.json').exists()):
        time.sleep(8)
    camera=PrecisionCamera(root)
    with np.load(next((root/'sem_data').glob('**/*.npz'))) as f:
        refs=f['rgb'][:8]
    assert refs[0].shape==(128,128,3),refs.shape
    variants={'native32':(torch.float32,torch.float32),'nativebf':(torch.bfloat16,torch.bfloat16),
              'native16':(torch.float16,torch.float16),'backbonebf':(torch.bfloat16,torch.float32),
              'headbf':(torch.float32,torch.bfloat16)}
    def forward(im,mode):
        a,b=variants[mode];arr=np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)).copy()
        x=camera.inputs(torch.from_numpy(arr[None]).cuda())
        with torch.autocast('cuda',dtype=a,enabled=a!=torch.float32):
            z=camera.cam.inertia.backbone(pixel_values=x).last_hidden_state
        with torch.autocast('cuda',dtype=b,enabled=b!=torch.float32):
            z=z.float();v=torch.cat([camera.cam.cls(z[:,0]),camera.cam.grid(grid(z)).flatten(1)],1)
        return camera.project(v.float()).half().cpu().numpy()
    for mode in variants:
        for i in range(8):forward(refs[i%len(refs)],mode)
    times={m:[] for m in variants};rng=np.random.default_rng(81123)
    for i in range(90):
        for k in rng.permutation(list(variants)):
            t=time.perf_counter();feature=forward(refs[i%len(refs)],k);times[k].append(1000*(time.perf_counter()-t))
            assert feature.shape==(1,544) and np.isfinite(feature).all()
    atomic(work/'native_latency.json',dict(device=torch.cuda.get_device_name(),trials=90,
        path='One real 128×128 uint8 exterior camera, PIL bicubic resize to 224, CPU-to-GPU transfer, original v1c backbone and heads, source FP32 PCA and FP16 17×32 feature returned to CPU. Wall clock covers conversion and synchronization. Excludes simulator, action policy and other streams.',
        results={k:dict(median_ms=float(np.median(v)),p90_ms=float(np.percentile(v,90)),samples=v) for k,v in times.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;run(a.root)

