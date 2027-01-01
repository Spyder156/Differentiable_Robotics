"""A true input restriction applied before any camera query or robot-state embedding."""
import torch
from model import IntentMotor,Policy,PixelActor

class NoPriorCameraObserver(PixelActor):
    def encode_tokens(self,front,wrist,q,previous,language):
        return super().encode_tokens(front,wrist,q,torch.zeros_like(previous),language)

class NoPriorMotor(IntentMotor):
    def __init__(self,removed=False):
        super().__init__('intention');self.removed=removed
        if removed:
            self.parent=NoPriorCameraObserver('fixed')
            self.parent.requires_grad_(False);self.parent.motor.requires_grad_(True)

    @classmethod
    def load(cls,path,device='cuda',kind=None):
        ck=torch.load(path,weights_only=True,map_location='cpu');m=cls(ck['removed'])
        m.load_state_dict(ck['state'])
        if kind is not None:m.kind=kind
        return m.to(device).eval()

class NoPriorPolicy(Policy):
    @classmethod
    def load(cls,path,device='cuda',kind='intention',schedule='fixed'):
        if kind!='intention' or schedule!='fixed':raise ValueError('Registered no-prior native study uses fixed10 intentions')
        return cls(NoPriorMotor.load(path,device,kind),device,schedule)
