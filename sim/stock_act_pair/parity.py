"""Measure raw upstream ACT parity against shared image feature execution."""
import sys
from pathlib import Path
import torch
from network import PairedACT, factory, CAM, OBS, ENV, W, K
from data import dump


def run(destination):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    reference = factory()
    torch.manual_seed(11)
    pair = PairedACT('stock')
    torch.manual_seed(91)
    rgb = torch.randint(0, 256, (2, 1, 2, 64, 64, 3), dtype=torch.uint8)
    q = torch.randn(2, 8)
    goal = torch.eye(W)[:2]
    action = torch.randn(2, K, 7)
    pad = torch.zeros(2, K, dtype=torch.bool)
    images = rgb[:, 0].permute(0, 1, 4, 2, 3).float() / 255
    raw = {CAM[i]: images[:, i] for i in range(2)}
    raw.update({OBS: q, ENV: goal, 'action': action, 'action_is_pad': pad})
    shared = pair.batch(pair.camera_features(rgb)[:, 0], q, goal, target=action, padding=pad)
    torch.manual_seed(921)
    loss1, report1 = reference(raw)
    torch.manual_seed(921)
    loss2, report2 = pair.stock(shared)
    reference.eval()
    pair.eval()
    a = reference.model(raw | {'observation.images': [raw[c] for c in CAM]})[0]
    b = pair.predict(shared)[0]
    action_delta = float((a - b).abs().max().detach())
    loss_delta = float((loss1 - loss2).abs().detach())
    assert action_delta < 5e-5 and loss_delta < 1e-4
    dump(destination, dict(max_action_difference=action_delta, loss_difference=loss_delta,
                           raw=report1, shared=report2, torch=str(torch.__version__)))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
