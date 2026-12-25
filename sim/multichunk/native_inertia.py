"""External-camera INERTIA-v1c feature path used only by fused model conditions."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from grasp_state import Features


class OnlineInertia:
    def __init__(self, device='cuda'):
        self.device=torch.device(device)
        checkpoint=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')
        self.encoder=Features(checkpoint).to(device).eval()
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]

    @torch.inference_mode()
    def __call__(self, image):
        rgb=np.asarray(Image.fromarray(image).resize((224,224),Image.Resampling.BICUBIC))
        x=torch.as_tensor(np.stack([rgb]),device=self.device).permute(0,3,1,2).float()/255
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            vector=self.encoder((x-self.mean)/self.std)[0].float()
        if vector.shape!=(2304,):
            raise ValueError('Expected INERTIA class token and 4-by-4 spatial grid')
        return vector
