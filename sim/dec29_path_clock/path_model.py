"""Local turns in the entire native INERTIA space and a matched direct readout."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VISUAL = 256 + 16 * 128
HISTORY = 8
TICKS = 10
SEEDS = (11, 22, 33)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PathClock(nn.Module):
    def __init__(self, context_size):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(context_size, 96), nn.LayerNorm(96), nn.GELU())
        self.sensor = nn.Linear(VISUAL + 15, 128)
        self.memory = nn.GRU(128 + 96, 128, batch_first=True)
        self.residual = nn.Linear(128, VISUAL, bias=False)
        self.direct = nn.Sequential(nn.Linear(3 * VISUAL, 96), nn.GELU(), nn.Linear(96, 1))
        self.sequence = nn.Sequential(nn.Linear(VISUAL, 160), nn.GELU(), nn.Linear(160, 2 * TICKS * 7))
        self.offset = nn.Parameter(torch.tensor(-1.0))
        self.log_gain = nn.Parameter(torch.tensor(1.0))

    def geometric_benefit(self, a, b, stable, context, turn):
        return self.offset + F.softplus(self.log_gain) * turn

    def forward(self, x, context, kind):
        instruction_plan = self.context(context)[:, None].expand(-1, x.shape[1], -1)
        h = self.memory(torch.cat([self.sensor(x).tanh(), instruction_plan], dim=-1))[0]
        z = x[:, :, :VISUAL] + self.residual(h)
        first = z[:, -2] - z[:, -3]
        second = z[:, -1] - z[:, -2]
        a = F.normalize(first, dim=-1, eps=1e-6)
        b = F.normalize(second, dim=-1, eps=1e-6)
        # Chord length is monotone in angle through a half turn and stable at zero.
        stable = (first.norm(dim=-1) > 1e-5) & (second.norm(dim=-1) > 1e-5)
        turn = torch.where(stable, (b-a).norm(dim=-1) / 2, 0.)
        if kind == 'geometry':
            benefit = self.geometric_benefit(a, b, stable, instruction_plan[:, -1], turn)
        elif kind == 'direct':
            benefit = self.direct(torch.cat([z[:, -1], first, second], dim=-1)).squeeze(-1)
        else:
            raise ValueError(kind)
        return benefit.tanh(), self.sequence(z[:, -1]).reshape(-1, 2, TICKS, 7), turn


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def fit(data, out, regime, kind, seed, ordered, factory=PathClock, minimum_step=0):
    torch.manual_seed(seed)
    src = (data['split'] == 'train') & data['eligible']
    if regime == 'quarter':
        src &= np.isin(data['task'], ['object_0', 'spatial_1'])
    val = (data['split'] == 'val') & data['eligible']
    x, c, target, mask = [tensor(data[k]) for k in ('x','context','future','valid')]
    y = tensor(data['success'][:,1].astype(float) - data['success'][:,0].astype(float))
    src_i = torch.from_numpy(np.flatnonzero(src))
    val_i = torch.from_numpy(np.flatnonzero(val))
    mu = x[src_i].mean((0,1)); sd = x[src_i].std((0,1)).clamp_min(.025)
    cm = c[src_i].mean(0); cs = c[src_i].std(0).clamp_min(.05)
    x = ((x-mu)/sd).clamp(-12,12); c = ((c-cm)/cs).clamp(-12,12)
    am = target[src_i][mask[src_i].bool()].mean(0)
    ast = target[src_i][mask[src_i].bool()].std(0).clamp_min(.05)
    target = (target-am)/ast
    net = factory(c.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.00075, weight_decay=0.015)
    def losses(indices):
        pred, path, _ = net(x[indices], c[indices], kind)
        v = mask[indices]
        controls = F.smooth_l1_loss(path, target[indices], reduction='none').mean(-1)
        seq = (controls*v).sum() / v.sum().clamp_min(1)
        payoff = F.smooth_l1_loss(pred, y[indices])
        return payoff + (.3*seq if ordered else 0), payoff, seq
    best = float('inf'); history = []; state = None
    for step in range(301):
        if step % 25 == 0:
            with torch.no_grad():
                valid_loss, benefit_loss, path_loss = losses(val_i)
                history.append([step, float(benefit_loss), float(path_loss)])
                if step >= minimum_step and float(valid_loss) < best:
                    best = float(valid_loss)
                    state = {k:v.detach().clone() for k,v in net.state_dict().items()}
                    chosen = step
        if step == 300: break
        ix = src_i[torch.randint(len(src_i), (min(32,len(src_i)),))]
        loss, _, _ = losses(ix)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step()
    net.load_state_dict(state)
    with torch.no_grad():
        score, _, turn = net(x,c,kind)
    fname = f'{regime}_{kind}_{seed}_ordered{int(ordered)}'
    torch.save(dict(weights=state,mu=mu,sd=sd,cm=cm,cs=cs,am=am,ast=ast,kind=kind,
                    n=len(src_i),selected=chosen),out/(fname+'.pt'))
    np.savez(out/(fname+'.npz'), score=score.numpy(),raw_turn=turn.numpy(),src=src,
             trace=history,selected=chosen,task=data['task'],key=data['key'])
    print(fname,'selected',chosen,'training',len(src_i),'validation',len(val_i),flush=True)


def train(root):
    data = load_data(root/'inputs.npz'); out = root/'models';out.mkdir(exist_ok=True)
    for ordered, regime in [(True,'full'),(True,'quarter'),(False,'full')]:
        for seed in SEEDS:
            for kind in ('geometry','direct'):
                name=f'{regime}_{kind}_{seed}_ordered{int(ordered)}'
                if not (out/(name+'.npz')).is_file(): fit(data,out,regime,kind,seed,ordered)
    thresholds = {}
    for kind in ('geometry','direct'):
        parts=[load_data(out/f'full_{kind}_{s}_ordered1.npz') for s in SEEDS]
        scores=np.mean([a['score'] for a in parts],axis=0)
        thresholds[kind]=float(np.median(scores[parts[0]['src']]))
    (root/'fit_lock.json').write_text(json.dumps(dict(weights={p.name:sha(p) for p in sorted(out.glob('*.pt'))},
        inputs_sha=sha(root/'inputs.npz'),threshold=thresholds,model_sha=sha(__file__)),indent=2))


if __name__=='__main__':
    import sys
    torch.set_num_threads(3)
    train(Path(sys.argv[1]))
