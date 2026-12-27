"""Trace parameter, activation, projection and storage precision using actual images."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from precision_features import PrecisionCamera, rows
from train import atomic,sha


def dtype(x):
    if isinstance(x,torch.Tensor):return str(x.dtype).replace('torch.','')
    if hasattr(x,'last_hidden_state'):return dtype(x.last_hidden_state)
    if isinstance(x,(list,tuple)):return [dtype(t) for t in x]
    return type(x).__name__


@torch.inference_mode()
def run(root):
    camera=PrecisionCamera(root);backbone=camera.cam.inertia.backbone
    ch=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')
    ck=torch.load(ch,map_location='cpu',weights_only=True)
    weights={key:dict(Counter(dtype(x) for x in ck[key].values())) for key in ['backbone','head_cls','head_grid']}
    with np.load(rows(root,False)[0][1]) as d:im=torch.from_numpy(d['history'][:1]).cuda()
    modes={}
    for precision,bf in [('full_fp32',False),('native_autocast_bf16',True)]:
        observed={};handles=[]
        def hook(name):
            def save(module,args,out):observed[name]=dict(input=dtype(args),output=dtype(out))
            return save
        for name,module in backbone.named_modules():
            if (name.startswith(('embeddings','encoder.layer.0.','encoder.layer.11.')) and
                    isinstance(module,(torch.nn.Conv2d,torch.nn.Linear,torch.nn.LayerNorm))) or name in ('encoder.layer.0','encoder.layer.11','layernorm'):
                handles.append(module.register_forward_hook(hook(name)))
        for name,module in [('scene.fc0',camera.cam.cls[0]),('scene.fc2',camera.cam.cls[2]),('region.fc',camera.cam.grid)]:
            handles.append(module.register_forward_hook(hook(name)))
        normalized=camera.inputs(im);z=camera.trunk(normalized,bf);v=camera.head(z,bf);p=camera.project(v)
        for h in handles:h.remove()
        modes[precision]=dict(input=dtype(im),normalized=dtype(normalized),modules=observed,
             final_backbone=dtype(z),joined_head_after_explicit_float=dtype(v),projected=dtype(p),archived=dtype(p.half()),
             restored_policy_dtype=dtype(p.half().float()))
    # Confirm true native implementation holds all layers including the regional pool under one context.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=backbone(pixel_values=camera.inputs(im)).last_hidden_state
        from precision_features import grid
        a=camera.cam.cls(y[:,0]);b=camera.cam.grid(grid(y));native=torch.cat([a,b.flatten(1)],1)
    modeled=camera.head(camera.trunk(camera.inputs(im),True),True)
    atomic(root/'precision_physical/lineage.json',dict(checkpoint=sha(ch),stored_weight_dtypes=weights,
        source_image='first source physical start, first exterior image',modes=modes,
        actual_joined_native_before_float=dtype(native),literal_native_parity=float((modeled-native.float()).abs().max()),
        literal_joined_native_vs_reloaded_export=float((native.float()-native.half().float()).abs().max())))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;run(a.root)

