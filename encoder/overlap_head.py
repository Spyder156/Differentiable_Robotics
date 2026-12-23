"""Add a current-observation correction and overlapping action forecasts to a fixed-10 executor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class OverlapHead(nn.Module):
    def __init__(self, d=256, horizon=10):
        super().__init__()
        self.horizon = horizon
        self.correction = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.forecast = nn.Sequential(nn.Linear(2*d+7, d), nn.GELU(), nn.Linear(d, 7*(horizon-1)))

    def destination(self, first, move):
        return first + move + self.correction(torch.cat([first, move], -1))

    def actions(self, current, destination, immediate):
        residual = self.forecast(torch.cat([current, destination-current, immediate], -1))
        future = immediate[..., None, :] + residual.unflatten(-1, (self.horizon-1, 7))
        return torch.cat([immediate[..., None, :], future], -2)


def blend(plans):
    """Plans are oldest first and end at the current step. Match commands by execution time."""
    query = torch.stack([p[len(plans)-1-i] for i,p in enumerate(plans)])
    w = (-0.01*torch.arange(len(plans), device=query.device)).softmax(0)
    return (w[:, None]*query).sum(0)


def main():
    from one_cut import episode_splits
    import tokenizer_train5 as base

    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(base.ROOT)
    rd = root/'tokenizer5/tok7_lang_fixed10'
    assert base.LANG and not base.TASK_EMB
    surface, decoder, policy = base.Surface().cuda(), base.DestDecoder().cuda(), base.Policy(base.D).cuda()
    surface.load_state_dict(torch.load(rd/'model.pt', weights_only=True)['surf'])
    ck = torch.load(rd/'policy.pt', weights_only=True)
    decoder.load_state_dict(ck['dec'])
    policy.load_state_dict(ck['pol'], strict=False)
    for module in (surface, decoder, policy):
        module.requires_grad_(False).eval()
    rng = np.random.default_rng(123)
    torch.manual_seed(123)
    splits = episode_splits(sorted((root/'frozen_feats').glob('episode_*.npz')), rng, 320, 60)
    data = {}
    def t(x):
        return torch.as_tensor(x, device='cuda')
    with np.load(rd/'norm.npz') as f:
        norm = dict(f)
    with torch.no_grad():
        for name, files in splits.items():
            chunks = []
            for path in files:
                with np.load(path) as e:
                    a = t((e['actions']-norm['a_mean'])/norm['a_std'])
                    task = int(e['task_index'])
                    x = np.concatenate([e['cls'],e['grid'].reshape(len(a),-1)],1).astype('float32')
                    x = t((base.ema(x,.25)-norm['x_mean'])/norm['x_std'])[None]
                h = surface(x,torch.ones(x.shape[:2],device='cuda',dtype=torch.bool),
                            words=t(base.TEXT['tokens'][[task]]).float(),wmask=t(base.TEXT['mask'][[task]]).bool())[0]
                count = (len(a)+9)//10
                hist = h.new_zeros(1,count,2*base.D)
                for j in range(count):
                    s = 10*j
                    move = policy(t([task]),h[:1],hist[:,:j+1])[0,-1]
                    hist[0,j] = torch.cat([h[s],move])
                    if s+19 <= len(a):
                        chunks.append((h[s:s+10],move,a[s:s+19]))
            data[name] = tuple(torch.stack(field) for field in zip(*chunks))
            print(name,len(chunks),flush=True)
    head = OverlapHead().cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=0.0002)
    def predict(batch, correct=True):
        h, move, actions = batch
        first = h[:,0]
        dest = head.destination(first,move) if correct else first+move
        pad = torch.zeros(h.shape[:2],device='cuda',dtype=torch.bool)
        immediate = decoder(h,dest,first,pad)
        plans = head.actions(h,dest[:,None].expand_as(h),immediate)
        return plans,actions.unfold(1,10,1).transpose(-1,-2)
    for _ in range(1000):
        ix = rng.integers(len(data['train'][0]), size=40)
        plans, targets = predict([v[ix] for v in data['train']])
        loss = F.l1_loss(plans[:,:,0],targets[:,:,0]) + F.l1_loss(plans[:,:,1:],targets[:,:,1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(head.state_dict(),args.out/'head.pt')
    metrics = {}
    with torch.no_grad():
        for split in ('validation','unseen'):
            totals = np.zeros(4)
            sets = data[split]
            for s in range(0,len(sets[0]),64):
                batch = [v[s:s+64] for v in sets]
                p,y = predict(batch)
                orig,_ = predict(batch,False)
                # At frame nine all ten overlapping forecasts exist within this move.
                ens = torch.stack([blend(list(plans)) for plans in p])
                vals = [(orig[:,:,0]-y[:,:,0]).abs().mean(),(p[:,:,0]-y[:,:,0]).abs().mean(),
                        (p[:,9,0]-y[:,9,0]).abs().mean(),(ens-y[:,9,0]).abs().mean()]
                totals += len(p)*np.array([float(x) for x in vals])
            metrics[split] = dict(zip(('original','corrected','frame9_fresh','frame9_blend'),totals/len(sets[0])))
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)


if __name__=='__main__':
    main()
