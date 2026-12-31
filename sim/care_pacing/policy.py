"""Learned actuator-rate head; frozen plan generator remains unchanged."""
import numpy as np
import torch
from torch import nn

SPEEDS = np.asarray([1., .5, 0.], np.float32)


def input_vector(pose, q, previous, plan, age):
    """Only arrived robot/sensor geometry and the existing plan. No phase annotations."""
    x = np.asarray(plan)[age:age+5]
    assert x.shape == (5, 7)
    return np.concatenate((pose['mixed'], pose['delta'], pose['axis'], q, previous,
                           x.ravel(), [age/10,pose['bend'],pose['signed'],pose['margin']])).astype('f')


class PaceHead(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x):
        return self.net(x)


class RatePolicy:
    def __init__(self, packet):
        self.mean = packet['mean']
        self.scale = packet['scale']
        self.network = PaceHead(len(self.mean))
        self.network.load_state_dict(packet['state'])
        self.network.eval()
        self.price = float(packet['price'])

    @torch.inference_mode()
    def predict(self, inputs):
        x = (torch.from_numpy(inputs) - self.mean)/self.scale
        values = self.network(x.clamp(-5, 5)).numpy()
        values = np.r_[0., values-self.price]
        return int(values.argmax()), values
